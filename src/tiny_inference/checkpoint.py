"""Checkpoint save/load for TinyTransformer (+ its BPE tokenizer).

JSON format, version 1. Two weight encodings:

- float: every weight as a JSON number. Python's json writes floats
  with repr precision, so a float checkpoint round-trips exactly.
- quantized: every weight matrix as int8 qvalues + per-row scales
  (see quantize.py); bias1 stays float (it is `hidden` values).
  Loading dequantizes, so the loaded model is the int8 approximation
  of the saved one — the quality delta is measurable with
  train.evaluate, and eval/run_eval.py reports it.

Note on sizes: JSON text is not a compact binary format. A quantized
checkpoint's JSON file is smaller than the float one, but larger than
the theoretical int8 serialized size (1 byte/value + scale/row)
reported by the eval. Both numbers are reported; neither is hidden.
"""
from __future__ import annotations

import copy
import json

from .model import TinyTransformer
from .quantize import QuantizedMatrix, quantize_matrix
from .tokenizer import BPETokenizer

FORMAT = "tiny-inference-checkpoint"
VERSION = 1
_MATRIX_NAMES = ("embed", "pos_embed", "wq", "wk", "wv", "wo",
                 "w1", "w2", "head")


def quantized_copy(model):
    """A copy of `model` with every weight matrix replaced by its
    int8-quantize-then-dequantize approximation (bias1 unchanged)."""
    clone = copy.deepcopy(model)
    for name in _MATRIX_NAMES:
        setattr(clone, name, quantize_matrix(getattr(model, name)).dequantize())
    return clone


def save_checkpoint(path, model, tokenizer=None, metadata=None,
                    quantized=False):
    """Write a checkpoint; returns the payload dict that was written."""
    weights = {}
    for name in _MATRIX_NAMES:
        matrix = getattr(model, name)
        if quantized:
            q = quantize_matrix(matrix)
            weights[name] = {"qvalues": q.qvalues, "scales": q.scales}
        else:
            weights[name] = matrix
    payload = {
        "format": FORMAT,
        "version": VERSION,
        "quantized": bool(quantized),
        "dims": {"vocab_size": model.vocab_size, "d_model": model.d_model,
                 "hidden": model.hidden, "max_len": model.max_len},
        "tokenizer": tokenizer.to_dict() if tokenizer is not None else None,
        "weights": weights,
        "bias1": model.bias1,
        "metadata": metadata or {},
    }
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)
    return payload


def _expected_shapes(dims):
    v, d, h, m = (dims["vocab_size"], dims["d_model"],
                  dims["hidden"], dims["max_len"])
    return {"embed": (v, d), "pos_embed": (m, d), "wq": (d, d),
            "wk": (d, d), "wv": (d, d), "wo": (d, d), "w1": (h, d),
            "w2": (d, h), "head": (v, d)}


def _check_shape(name, matrix, shape):
    rows, cols = shape
    if len(matrix) != rows or any(len(r) != cols for r in matrix):
        raise ValueError(f"checkpoint matrix {name!r} has wrong shape, "
                         f"expected {rows}x{cols}")


def load_checkpoint(path):
    """Load a checkpoint. Returns (model, tokenizer_or_None, metadata).

    Raises ValueError on a wrong format/version, inconsistent dims,
    wrong matrix shapes, or a tokenizer whose vocab does not match
    the model's vocab_size.
    """
    with open(path, encoding="utf-8") as fh:
        payload = json.load(fh)
    if payload.get("format") != FORMAT:
        raise ValueError(f"not a {FORMAT} file")
    if payload.get("version") != VERSION:
        raise ValueError(f"unsupported checkpoint version {payload.get('version')!r}")
    dims = payload["dims"]
    model = TinyTransformer(vocab_size=dims["vocab_size"],
                            d_model=dims["d_model"], hidden=dims["hidden"],
                            max_len=dims["max_len"], seed=0)
    shapes = _expected_shapes(dims)
    for name in _MATRIX_NAMES:
        entry = payload["weights"][name]
        if payload.get("quantized"):
            rows, cols = shapes[name]
            _check_shape(name, entry["qvalues"], (rows, cols))
            if len(entry["scales"]) != rows:
                raise ValueError(f"checkpoint matrix {name!r}: scales length "
                                 f"{len(entry['scales'])} != rows {rows}")
            if any(not isinstance(q, int) or not -127 <= q <= 127
                   for row in entry["qvalues"] for q in row):
                raise ValueError(f"checkpoint matrix {name!r}: qvalue outside [-127, 127]")
            matrix = QuantizedMatrix(entry["qvalues"], entry["scales"],
                                     rows, cols).dequantize()
        else:
            matrix = entry
            _check_shape(name, matrix, shapes[name])
        setattr(model, name, [[float(v) for v in row] for row in matrix])
    bias1 = payload["bias1"]
    if len(bias1) != dims["hidden"]:
        raise ValueError("checkpoint bias1 has wrong length")
    model.bias1 = [float(v) for v in bias1]
    tokenizer = None
    if payload.get("tokenizer") is not None:
        tokenizer = BPETokenizer.from_dict(payload["tokenizer"])
        if tokenizer.vocab_size != dims["vocab_size"]:
            raise ValueError(f"tokenizer vocab {tokenizer.vocab_size} != "
                             f"model vocab_size {dims['vocab_size']}")
    return model, tokenizer, payload.get("metadata") or {}
