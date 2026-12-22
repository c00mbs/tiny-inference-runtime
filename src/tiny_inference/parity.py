"""Quantization parity harness: float reference vs int8 approximation.

``quantize.py`` measures weight-space error; parity measures what a user
of the runtime actually sees -- do the *outputs* still agree? Three
levels, cheapest first:

* ``vector_parity``  -- one float vector vs its approximation (logits):
  max/mean abs error, cosine, argmax agreement, top-k overlap, and the
  KL divergence between the two softmax distributions.
* ``matrix_parity``  -- float matvec vs int8 matvec over probe vectors
  (basis vectors, which extract exact columns, plus seeded Gaussian
  probes), aggregated worst-case and mean.
* ``model_parity``   -- end to end: original TinyTransformer vs its
  ``quantized_copy`` on prompt token ids, plus greedy-generation parity
  (first step where greedy decoding diverges, if it does).

Every report carries an explicit ``passed`` verdict against caller-set
tolerances with named failure reasons. Parity is a gate, not a vibe:
defaults are deliberately strict enough that a broken quantizer (wrong
scale, transposed rows, off-by-one clamp) fails loudly.
"""
from __future__ import annotations

import math
import random

from .checkpoint import quantized_copy
from .model import matvec
from .quantize import quantize_matrix
from .sampling import greedy, softmax


def _top_k(vec, k):
    return {i for i, _v in sorted(enumerate(vec), key=lambda kv: (-kv[1], kv[0]))[:k]}


def _kl(p, q):
    return sum(pi * math.log(pi / qi) for pi, qi in zip(p, q) if pi > 0)


def vector_parity(reference, approx, top_k=5):
    """Output-space agreement between two equal-length float vectors."""
    if len(reference) != len(approx) or not reference:
        raise ValueError("vectors must be non-empty and equal length")
    errors = [abs(a - b) for a, b in zip(reference, approx)]
    dot = sum(a * b for a, b in zip(reference, approx))
    na = math.sqrt(sum(a * a for a in reference))
    nb = math.sqrt(sum(b * b for b in approx))
    k = max(1, min(top_k, len(reference)))
    ref_top, app_top = _top_k(reference, k), _top_k(approx, k)
    return {
        "max_abs_error": max(errors),
        "mean_abs_error": sum(errors) / len(errors),
        "cosine_similarity": dot / (na * nb) if na and nb else 1.0,
        "argmax_agree": max(range(len(reference)), key=lambda i: reference[i])
                        == max(range(len(approx)), key=lambda i: approx[i]),
        "top_k": k,
        "top_k_overlap": len(ref_top & app_top) / k,
        "kl_softmax": _kl(softmax(reference), softmax(approx)),
    }


def probe_vectors(dim, n_random=16, seed=0):
    """Basis vectors (exact column probes) + seeded Gaussian probes."""
    if dim <= 0:
        raise ValueError("dim must be positive")
    probes = [[1.0 if j == i else 0.0 for j in range(dim)] for i in range(dim)]
    rng = random.Random(seed)
    for _ in range(n_random):
        probes.append([rng.gauss(0.0, 1.0 / math.sqrt(dim)) for _ in range(dim)])
    return probes


def matrix_parity(matrix, probes=None, seed=0):
    """Float matvec vs int8 matvec agreement over probe vectors."""
    quantized = quantize_matrix(matrix)
    cols = len(matrix[0])
    probes = probes if probes is not None else probe_vectors(cols, seed=seed)
    if not probes:
        raise ValueError("probes must be non-empty")
    rows = [vector_parity(matvec(matrix, x), quantized.matvec(x),
                          top_k=min(5, len(matrix))) for x in probes]
    return {
        "rows": len(matrix), "cols": cols, "n_probes": len(probes),
        "worst_max_abs_error": max(r["max_abs_error"] for r in rows),
        "mean_max_abs_error": sum(r["max_abs_error"] for r in rows) / len(rows),
        "min_cosine_similarity": min(r["cosine_similarity"] for r in rows),
        "argmax_agreement_rate": sum(r["argmax_agree"] for r in rows) / len(rows),
        "mean_top_k_overlap": sum(r["top_k_overlap"] for r in rows) / len(rows),
        "compression_ratio": quantized.nbytes_float32 / quantized.nbytes_int8,
    }


def greedy_divergence(model_a, model_b, prompt_ids, max_new_tokens=16):
    """First greedy step where two models disagree (None = full parity)."""
    gen_a = model_a.generate(prompt_ids, max_new_tokens, greedy)
    gen_b = model_b.generate(prompt_ids, max_new_tokens, greedy)
    for step, (a, b) in enumerate(zip(gen_a, gen_b)):
        if a != b:
            return {"step": step, "reference_token": a, "approx_token": b,
                    "reference": gen_a, "approx": gen_b}
    return None


def model_parity(model, prompts, top_k=5, max_new_tokens=16,
                 tolerances=None):
    """End-to-end float vs int8 parity verdict for a TinyTransformer.

    Tolerances (all optional): ``max_logit_error``, ``min_argmax_rate``,
    ``min_top_k_overlap``, ``max_kl``, ``require_greedy_parity``.
    """
    if not prompts:
        raise ValueError("prompts must be non-empty")
    tol = {"max_logit_error": 0.5, "min_argmax_rate": 0.8,
           "min_top_k_overlap": 0.6, "max_kl": 0.1,
           "require_greedy_parity": False}
    tol.update(tolerances or {})
    approx_model = quantized_copy(model)
    per_prompt = []
    divergences = []
    for prompt in prompts:
        ref_logits = model.forward_full(list(prompt))
        app_logits = approx_model.forward_full(list(prompt))
        per_prompt.append(vector_parity(ref_logits, app_logits, top_k=top_k))
        divergences.append(
            greedy_divergence(model, approx_model, list(prompt),
                              max_new_tokens=max_new_tokens))
    n = len(prompts)
    report = {
        "n_prompts": n,
        "worst_max_logit_error": max(r["max_abs_error"] for r in per_prompt),
        "mean_max_logit_error": sum(r["max_abs_error"] for r in per_prompt) / n,
        "argmax_agreement_rate": sum(r["argmax_agree"] for r in per_prompt) / n,
        "mean_top_k_overlap": sum(r["top_k_overlap"] for r in per_prompt) / n,
        "mean_kl_softmax": sum(r["kl_softmax"] for r in per_prompt) / n,
        "min_cosine_similarity": min(r["cosine_similarity"] for r in per_prompt),
        "greedy_parity_rate": sum(d is None for d in divergences) / n,
        "greedy_divergences": [d for d in divergences if d is not None],
        "tolerances": tol,
    }
    reasons = []
    if report["worst_max_logit_error"] > tol["max_logit_error"]:
        reasons.append("worst_max_logit_error exceeds tolerance")
    if report["argmax_agreement_rate"] < tol["min_argmax_rate"]:
        reasons.append("argmax_agreement_rate below tolerance")
    if report["mean_top_k_overlap"] < tol["min_top_k_overlap"]:
        reasons.append("mean_top_k_overlap below tolerance")
    if report["mean_kl_softmax"] > tol["max_kl"]:
        reasons.append("mean_kl_softmax exceeds tolerance")
    if tol["require_greedy_parity"] and report["greedy_divergences"]:
        reasons.append("greedy generation diverges")
    report["passed"] = not reasons
    report["failure_reasons"] = reasons
    return report
