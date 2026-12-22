"""A small transformer-like block in pure Python, with a KV cache.

One causal self-attention layer (single head) + MLP, residual
connections, token + position embeddings, linear LM head. Weights
start as seeded random values; tiny_inference.train trains them by
full backpropagation and tiny_inference.checkpoint saves/loads them.
Untrained generations are meaningless by design.

Two execution paths must agree:
  forward_full(ids)  - recomputes every position (reference)
  forward_step(id, cache) - computes only the new position, reusing
                            cached K/V for all previous positions
"""
from __future__ import annotations
import math
import random


def matvec(matrix, x):
    out = []
    for row in matrix:
        acc = 0.0
        for w, xv in zip(row, x):
            acc += w * xv
        out.append(acc)
    return out


def _rand_matrix(rng, rows, cols, scale=None):
    s = scale if scale is not None else 1.0 / math.sqrt(cols)
    return [[rng.gauss(0.0, s) for _ in range(cols)] for _ in range(rows)]


class KVCache:
    """Per-layer K/V storage; position = number of cached tokens."""

    def __init__(self):
        self.keys = []
        self.values = []

    def __len__(self):
        return len(self.keys)

    def append(self, k, v):
        self.keys.append(k)
        self.values.append(v)

    def clear(self):
        self.keys.clear()
        self.values.clear()


class TinyTransformer:
    def __init__(self, vocab_size=384, d_model=24, hidden=48,
                 max_len=256, seed=0):
        if vocab_size < 2 or d_model < 2 or hidden < 2 or max_len < 1:
            raise ValueError("invalid model dimensions")
        self.vocab_size, self.d_model = vocab_size, d_model
        self.hidden, self.max_len = hidden, max_len
        rng = random.Random(seed)
        self.embed = _rand_matrix(rng, vocab_size, d_model, scale=0.5)
        self.pos_embed = _rand_matrix(rng, max_len, d_model, scale=0.1)
        self.wq = _rand_matrix(rng, d_model, d_model)
        self.wk = _rand_matrix(rng, d_model, d_model)
        self.wv = _rand_matrix(rng, d_model, d_model)
        self.wo = _rand_matrix(rng, d_model, d_model)
        self.w1 = _rand_matrix(rng, hidden, d_model)
        self.w2 = _rand_matrix(rng, d_model, hidden)
        self.head = _rand_matrix(rng, vocab_size, d_model)
        self.bias1 = [0.0] * hidden

    def weight_matrices(self):
        return {"embed": self.embed, "pos_embed": self.pos_embed,
                "wq": self.wq, "wk": self.wk, "wv": self.wv, "wo": self.wo,
                "w1": self.w1, "w2": self.w2, "head": self.head}

    def parameter_count(self):
        return sum(len(m) * len(m[0]) for m in self.weight_matrices().values())

    def _check(self, token_id, position):
        if not (0 <= token_id < self.vocab_size):
            raise ValueError(f"token id {token_id} outside vocab")
        if position >= self.max_len:
            raise ValueError("sequence exceeds max_len")

    def _block(self, x, q, keys, values):
        """Attention over keys/values (including current) + MLP residual."""
        d = self.d_model
        scale = 1.0 / math.sqrt(d)
        scores = [sum(qi * ki for qi, ki in zip(q, k)) * scale for k in keys]
        peak = max(scores)
        exps = [math.exp(s - peak) for s in scores]
        denom = sum(exps)
        attn = [0.0] * d
        for weight, v in zip(exps, values):
            w = weight / denom
            for j in range(d):
                attn[j] += w * v[j]
        projected = matvec(self.wo, attn)
        h = [xi + pi for xi, pi in zip(x, projected)]
        hidden = [max(0.0, v + b) for v, b in zip(matvec(self.w1, h), self.bias1)]
        mlp = matvec(self.w2, hidden)
        return [hi + mi for hi, mi in zip(h, mlp)]

    def forward_full(self, ids):
        """Logits at the final position, recomputing the whole prefix."""
        if not ids:
            raise ValueError("empty sequence")
        xs, qs, ks, vs = [], [], [], []
        for pos, tid in enumerate(ids):
            self._check(tid, pos)
            x = [e + p for e, p in zip(self.embed[tid], self.pos_embed[pos])]
            xs.append(x)
            qs.append(matvec(self.wq, x))
            ks.append(matvec(self.wk, x))
            vs.append(matvec(self.wv, x))
        out = None
        for pos in range(len(ids)):
            out = self._block(xs[pos], qs[pos], ks[:pos + 1], vs[:pos + 1])
        return matvec(self.head, out)

    def forward_step(self, token_id, cache: KVCache):
        """Logits for one new token, reusing/updating the KV cache."""
        pos = len(cache)
        self._check(token_id, pos)
        x = [e + p for e, p in zip(self.embed[token_id], self.pos_embed[pos])]
        q = matvec(self.wq, x)
        cache.append(matvec(self.wk, x), matvec(self.wv, x))
        out = self._block(x, q, cache.keys, cache.values)
        return matvec(self.head, out)

    def generate(self, prompt_ids, max_new_tokens, sampler, use_cache=True):
        """Autoregressive generation. sampler(logits) -> next token id."""
        if not prompt_ids:
            raise ValueError("empty prompt")
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens must be >= 0")
        ids = list(prompt_ids)
        generated = []
        if use_cache:
            cache = KVCache()
            logits = None
            for tid in ids:
                logits = self.forward_step(tid, cache)
            for _ in range(max_new_tokens):
                nxt = sampler(logits)
                generated.append(nxt)
                ids.append(nxt)
                if len(generated) < max_new_tokens:
                    logits = self.forward_step(nxt, cache)
        else:
            for _ in range(max_new_tokens):
                logits = self.forward_full(ids)
                nxt = sampler(logits)
                generated.append(nxt)
                ids.append(nxt)
        return generated
