"""Config loading with strict validation (unknown keys are errors)."""
from __future__ import annotations
import json

DEFAULTS = {
    "vocab_size": 416,
    "d_model": 24,
    "hidden": 48,
    "max_len": 256,
    "seed": 0,
    "num_merges": 160,
    "max_batch": 4,
    "sampling": "greedy",
    "top_k": 10,
    "temperature": 1.0,
}
_INT_KEYS = {"vocab_size", "d_model", "hidden", "max_len", "seed",
             "num_merges", "max_batch", "top_k"}


def validate_config(cfg: dict) -> dict:
    if not isinstance(cfg, dict):
        raise ValueError("config must be a JSON object")
    unknown = set(cfg) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    out = dict(DEFAULTS)
    for key, value in cfg.items():
        if key in _INT_KEYS:
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{key} must be an integer")
        elif key == "temperature":
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("temperature must be a number")
            value = float(value)
        elif key == "sampling":
            if value not in ("greedy", "top_k"):
                raise ValueError("sampling must be 'greedy' or 'top_k'")
        out[key] = value
    if out["vocab_size"] < 257:
        raise ValueError("vocab_size must cover 256 byte symbols + merges")
    if out["d_model"] < 2 or out["hidden"] < 2 or out["max_len"] < 8:
        raise ValueError("d_model/hidden/max_len too small")
    if out["num_merges"] < 0 or out["max_batch"] < 1 or out["top_k"] < 1:
        raise ValueError("num_merges/max_batch/top_k out of range")
    if out["temperature"] <= 0:
        raise ValueError("temperature must be > 0")
    if 256 + out["num_merges"] > out["vocab_size"]:
        raise ValueError("vocab_size must be >= 256 + num_merges")
    return out


def load_config(path=None) -> dict:
    if path is None:
        return dict(DEFAULTS)
    with open(path, encoding="utf-8") as fh:
        return validate_config(json.load(fh))
