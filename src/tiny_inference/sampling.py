"""Greedy and top-k sampling over logits."""
from __future__ import annotations
import math
import random


def greedy(logits) -> int:
    if not logits:
        raise ValueError("empty logits")
    return max(range(len(logits)), key=lambda i: logits[i])


def softmax(logits, temperature=1.0):
    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    scaled = [v / temperature for v in logits]
    peak = max(scaled)
    exps = [math.exp(v - peak) for v in scaled]
    total = sum(exps)
    return [e / total for e in exps]


def top_k_sample(logits, k=10, temperature=1.0, rng=None) -> int:
    if k < 1:
        raise ValueError("k must be >= 1")
    rng = rng or random.Random()
    order = sorted(range(len(logits)), key=lambda i: logits[i], reverse=True)
    kept = order[:min(k, len(logits))]
    probs = softmax([logits[i] for i in kept], temperature)
    draw = rng.random()
    cumulative = 0.0
    for idx, p in zip(kept, probs):
        cumulative += p
        if draw < cumulative:
            return idx
    return kept[-1]


def make_sampler(strategy="greedy", k=10, temperature=1.0, seed=None):
    if strategy == "greedy":
        return greedy
    if strategy == "top_k":
        rng = random.Random(seed)
        return lambda logits: top_k_sample(logits, k=k,
                                           temperature=temperature, rng=rng)
    raise ValueError(f"unknown sampling strategy {strategy!r}")
