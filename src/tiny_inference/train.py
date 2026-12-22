"""Real gradient-descent training for TinyTransformer, stdlib only.

Full backpropagation through the whole block (embeddings, attention,
MLP, LM head, MLP bias) with hand-derived gradients, Adam, global-norm
gradient clipping, and deterministic seeded minibatch shuffling. The
analytic gradients are verified against finite differences in
tests/test_train_checkpoint.py.

Objective: mean next-token cross-entropy over all positions t < T-1 of
each sequence (predict ids[t+1] from ids[:t+1]). Perplexity is
exp(mean NLL) over the same positions.

Honesty notes: the corpus is synthetic and templated, so a low
held-out perplexity here shows the training machinery works and
generalises across held-out template combinations; it says nothing
about natural-language modelling quality.
"""
from __future__ import annotations

import math
import random
from operator import mul

PARAM_NAMES = ("embed", "pos_embed", "wq", "wk", "wv", "wo",
               "w1", "w2", "head", "bias1")


def _matvec(matrix, x):
    return [sum(map(mul, row, x)) for row in matrix]


def _transpose(matrix):
    return [list(col) for col in zip(*matrix)]


def _forward_cache(model, ids, need_last_logits=False):
    """Forward pass over all positions, keeping intermediates for backprop.

    Logits are computed for positions t < T-1 (the ones with a target),
    plus the final position when need_last_logits is set.
    """
    if len(ids) < 2:
        raise ValueError("sequence needs at least 2 tokens")
    d = model.d_model
    scale = 1.0 / math.sqrt(d)
    xs, qs, ks, vs = [], [], [], []
    for pos, tid in enumerate(ids):
        model._check(tid, pos)
        x = [e + p for e, p in zip(model.embed[tid], model.pos_embed[pos])]
        xs.append(x)
        qs.append(_matvec(model.wq, x))
        ks.append(_matvec(model.wk, x))
        vs.append(_matvec(model.wv, x))
    n_logits = len(ids) if need_last_logits else len(ids) - 1
    attn_weights, attns, hs, pres, hids, outs, logits = [], [], [], [], [], [], []
    for t in range(len(ids)):
        scores = [sum(map(mul, qs[t], ks[i])) * scale for i in range(t + 1)]
        peak = max(scores)
        exps = [math.exp(s - peak) for s in scores]
        denom = sum(exps)
        weights = [e / denom for e in exps]
        attn = [0.0] * d
        for w, v in zip(weights, vs[:t + 1]):
            for j in range(d):
                attn[j] += w * v[j]
        projected = _matvec(model.wo, attn)
        h = [xi + pi for xi, pi in zip(xs[t], projected)]
        pre = [v + b for v, b in zip(_matvec(model.w1, h), model.bias1)]
        hid = [v if v > 0.0 else 0.0 for v in pre]
        mlp = _matvec(model.w2, hid)
        out = [hi + mi for hi, mi in zip(h, mlp)]
        attn_weights.append(weights)
        attns.append(attn)
        hs.append(h)
        pres.append(pre)
        hids.append(hid)
        outs.append(out)
        if t < n_logits:
            logits.append(_matvec(model.head, out))
    return {"xs": xs, "qs": qs, "ks": ks, "vs": vs,
            "attn_weights": attn_weights, "attns": attns, "hs": hs,
            "pres": pres, "hids": hids, "outs": outs, "logits": logits}


def _forward_logits(model, ids, need_last_logits=False):
    """Lean forward pass returning only logits (no backprop cache).

    Same arithmetic order as _forward_cache, so results agree exactly;
    used by evaluate() and forward_all() where intermediates would be
    discarded.
    """
    if len(ids) < 2:
        raise ValueError("sequence needs at least 2 tokens")
    d = model.d_model
    scale = 1.0 / math.sqrt(d)
    n_logits = len(ids) if need_last_logits else len(ids) - 1
    ks, vs, logits = [], [], []
    for t, tid in enumerate(ids):
        model._check(tid, t)
        x = [e + p for e, p in zip(model.embed[tid], model.pos_embed[t])]
        q = _matvec(model.wq, x)
        ks.append(_matvec(model.wk, x))
        vs.append(_matvec(model.wv, x))
        if t >= n_logits:
            continue
        scores = [sum(map(mul, q, k)) * scale for k in ks]
        peak = max(scores)
        exps = [math.exp(v - peak) for v in scores]
        denom = sum(exps)
        attn = [0.0] * d
        for e, v in zip(exps, vs):
            w = e / denom
            for j in range(d):
                attn[j] += w * v[j]
        projected = _matvec(model.wo, attn)
        h = [xi + pi for xi, pi in zip(x, projected)]
        hid = [max(0.0, v + b)
               for v, b in zip(_matvec(model.w1, h), model.bias1)]
        mlp = _matvec(model.w2, hid)
        out = [hi + mi for hi, mi in zip(h, mlp)]
        logits.append(_matvec(model.head, out))
    return logits


def forward_all(model, ids):
    """Logits at every position (position t predicts the next token)."""
    return _forward_logits(model, ids, need_last_logits=True)


def _nll_and_dlogits(logits, target):
    peak = max(logits)
    exps = [math.exp(v - peak) for v in logits]
    denom = sum(exps)
    nll = peak + math.log(denom) - logits[target]
    dlogits = [e / denom for e in exps]
    dlogits[target] -= 1.0
    return nll, dlogits


def evaluate(model, sequences):
    """Mean next-token NLL, perplexity, and top-1 accuracy."""
    total_nll = 0.0
    correct = 0
    tokens = 0
    for ids in sequences:
        logits = _forward_logits(model, ids)
        for t, row in enumerate(logits):
            peak = max(row)
            total_nll += (peak + math.log(
                sum(math.exp(v - peak) for v in row)) - row[ids[t + 1]])
            tokens += 1
            if max(range(len(row)), key=lambda i: row[i]) == ids[t + 1]:
                correct += 1
    if tokens == 0:
        raise ValueError("no target tokens to evaluate")
    mean_nll = total_nll / tokens
    return {"loss": mean_nll, "perplexity": math.exp(mean_nll),
            "accuracy": correct / tokens, "target_tokens": tokens}


def _grad_from(a_vecs, b_vecs):
    """Matrix G with G[i][j] = sum_t a_vecs[t][i] * b_vecs[t][j]."""
    a_cols = list(zip(*a_vecs))
    b_cols = list(zip(*b_vecs))
    return [[sum(map(mul, ac, bc)) for bc in b_cols] for ac in a_cols]


def loss_and_gradients(model, sequences):
    """Mean next-token loss and exact gradients for every parameter.

    Gradients are averaged over all target positions in `sequences`,
    matching the loss. Returns (loss, grads) where grads maps each
    name in PARAM_NAMES to a matrix (or vector for bias1) shaped like
    the parameter.
    """
    sequences = [list(s) for s in sequences]
    total_targets = sum(len(s) - 1 for s in sequences)
    if total_targets <= 0:
        raise ValueError("no target tokens")
    d = model.d_model
    scale = 1.0 / math.sqrt(d)
    inv_n = 1.0 / total_targets
    head_t = _transpose(model.head)
    wq_t, wk_t, wv_t = _transpose(model.wq), _transpose(model.wk), _transpose(model.wv)
    wo_t, w1_t, w2_t = _transpose(model.wo), _transpose(model.w1), _transpose(model.w2)

    # Per-position vectors collected across the batch; matrix gradients
    # are formed at the end as A^T B products (see _grad_from).
    collect = {k: [] for k in ("x", "dq", "dk", "dv", "attn", "dproj",
                               "h", "dpre", "hid", "dout", "out", "dlogits")}
    embed_grad = [[0.0] * d for _ in range(model.vocab_size)]
    pos_grad = [[0.0] * d for _ in range(model.max_len)]
    bias1_grad = [0.0] * model.hidden
    total_nll = 0.0

    for ids in sequences:
        cache = _forward_cache(model, ids)
        n = len(ids) - 1  # positions with a target
        dlogits_seq = []
        for t in range(n):
            nll, dl = _nll_and_dlogits(cache["logits"][t], ids[t + 1])
            total_nll += nll
            dlogits_seq.append([v * inv_n for v in dl])
        dk = [[0.0] * d for _ in ids]
        dv = [[0.0] * d for _ in ids]
        dq_seq, dh_seq = [], []
        for t in range(n):
            dl = dlogits_seq[t]
            dout = _matvec(head_t, dl)
            # out = h + W2 relu(W1 h + b1)
            dhid = _matvec(w2_t, dout)
            dpre = [g if p > 0.0 else 0.0
                    for g, p in zip(dhid, cache["pres"][t])]
            dh = [a + b for a, b in zip(dout, _matvec(w1_t, dpre))]
            # h = x + Wo attn
            dattn = _matvec(wo_t, dh)
            weights = cache["attn_weights"][t]
            da = [sum(map(mul, dattn, cache["vs"][i])) for i in range(t + 1)]
            weighted = sum(w * a for w, a in zip(weights, da))
            dq = [0.0] * d
            for i in range(t + 1):
                ds = weights[i] * (da[i] - weighted) * scale
                ki, qi = cache["ks"][i], cache["qs"][t]
                for j in range(d):
                    dq[j] += ds * ki[j]
                    dk[i][j] += ds * qi[j]
                    dv[i][j] += weights[i] * dattn[j]
            collect["dlogits"].append(dl)
            collect["out"].append(cache["outs"][t])
            collect["dout"].append(dout)
            collect["hid"].append(cache["hids"][t])
            collect["dpre"].append(dpre)
            collect["h"].append(cache["hs"][t])
            collect["dproj"].append(dh)
            collect["attn"].append(cache["attns"][t])
            dq_seq.append(dq)
            dh_seq.append(dh)
            for j in range(model.hidden):
                bias1_grad[j] += dpre[j]
        # dx needs dk/dv fully accumulated over all attending positions.
        for t in range(n):
            dq, dh = dq_seq[t], dh_seq[t]
            dx = list(dh)  # residual x -> h
            for vec, mat_t in ((dq, wq_t), (dk[t], wk_t), (dv[t], wv_t)):
                contrib = _matvec(mat_t, vec)
                dx = [a + b for a, b in zip(dx, contrib)]
            collect["x"].append(cache["xs"][t])
            collect["dq"].append(dq)
            collect["dk"].append(dk[t])
            collect["dv"].append(dv[t])
            erow = embed_grad[ids[t]]
            prow = pos_grad[t]
            for j in range(d):
                erow[j] += dx[j]
                prow[j] += dx[j]

    grads = {
        "embed": embed_grad,
        "pos_embed": pos_grad,
        "wq": _grad_from(collect["dq"], collect["x"]),
        "wk": _grad_from(collect["dk"], collect["x"]),
        "wv": _grad_from(collect["dv"], collect["x"]),
        "wo": _grad_from(collect["dproj"], collect["attn"]),
        "w1": _grad_from(collect["dpre"], collect["h"]),
        "w2": _grad_from(collect["dout"], collect["hid"]),
        "head": _grad_from(collect["dlogits"], collect["out"]),
        "bias1": bias1_grad,
    }
    return total_nll * inv_n, grads


def _param_ref(model, name):
    return getattr(model, name)


def _zeros_like(param):
    if param and isinstance(param[0], list):
        return [[0.0] * len(row) for row in param]
    return [0.0] * len(param)


class Adam:
    """Adam optimizer over named model parameters (bias-corrected)."""

    def __init__(self, model, lr=0.005, betas=(0.9, 0.999), eps=1e-8,
                 trainable=PARAM_NAMES):
        if lr <= 0:
            raise ValueError("lr must be > 0")
        unknown = set(trainable) - set(PARAM_NAMES)
        if unknown:
            raise ValueError(f"unknown parameters: {sorted(unknown)}")
        self.lr, self.betas, self.eps = lr, betas, eps
        self.trainable = tuple(trainable)
        self.m = {n: _zeros_like(_param_ref(model, n)) for n in self.trainable}
        self.v = {n: _zeros_like(_param_ref(model, n)) for n in self.trainable}
        self.step_count = 0

    def step(self, model, grads, grad_clip=None):
        """One Adam update in place. Returns the pre-clip grad norm."""
        norm_sq = 0.0
        for name in self.trainable:
            g = grads[name]
            rows = g if g and isinstance(g[0], list) else [g]
            for row in rows:
                norm_sq += sum(v * v for v in row)
        norm = math.sqrt(norm_sq)
        clip_scale = 1.0
        if grad_clip is not None and norm > grad_clip:
            clip_scale = grad_clip / norm
        self.step_count += 1
        b1, b2 = self.betas
        bc1 = 1.0 - b1 ** self.step_count
        bc2 = 1.0 - b2 ** self.step_count
        for name in self.trainable:
            param = _param_ref(model, name)
            grad = grads[name]
            m_state, v_state = self.m[name], self.v[name]
            rows = range(len(param)) if param and isinstance(param[0], list) else [None]
            for r in rows:
                p_row = param[r] if r is not None else param
                g_row = grad[r] if r is not None else grad
                m_row = m_state[r] if r is not None else m_state
                v_row = v_state[r] if r is not None else v_state
                for j in range(len(p_row)):
                    g = g_row[j] * clip_scale
                    m_row[j] = b1 * m_row[j] + (1.0 - b1) * g
                    v_row[j] = b2 * v_row[j] + (1.0 - b2) * g * g
                    m_hat = m_row[j] / bc1
                    v_hat = v_row[j] / bc2
                    p_row[j] -= self.lr * m_hat / (math.sqrt(v_hat) + self.eps)
        return norm


def split_lines(lines, held_out_every=5):
    """Deterministic stride split: every Nth line (index N-1, 2N-1, ...)
    is held out. Returns (train_lines, held_out_lines), disjoint, in
    original order. Split before tokenizer training to avoid leakage.
    """
    if held_out_every < 2:
        raise ValueError("held_out_every must be >= 2")
    lines = [ln for ln in lines if ln.strip()]
    train = [ln for i, ln in enumerate(lines) if (i + 1) % held_out_every]
    held = [ln for i, ln in enumerate(lines) if not (i + 1) % held_out_every]
    if not train or not held:
        raise ValueError("split produced an empty side")
    return train, held


def train_model(model, train_sequences, epochs=25, lr=0.005, batch_size=16,
                seed=0, grad_clip=5.0, trainable=PARAM_NAMES, on_epoch=None,
                lr_schedule=None):
    """Train in place with Adam on seeded-shuffle minibatches.

    Returns a history list, one dict per epoch: the token-weighted
    mean minibatch loss seen during that epoch (each minibatch loss is
    measured before its update) and the number of optimizer steps.
    Fully deterministic for a given model init, data order, and seed.
    lr_schedule="cosine" decays the learning rate to 10% of `lr`
    over the run; None keeps it constant.
    """
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be >= 1")
    if lr_schedule not in (None, "cosine"):
        raise ValueError(f"unknown lr_schedule {lr_schedule!r}")
    sequences = [list(s) for s in train_sequences]
    if not sequences:
        raise ValueError("no training sequences")
    opt = Adam(model, lr=lr, trainable=trainable)
    total_steps = epochs * math.ceil(len(train_sequences) / batch_size)
    step_index = 0
    history = []
    for epoch in range(epochs):
        order = list(range(len(sequences)))
        random.Random(seed + epoch).shuffle(order)
        weighted_loss = 0.0
        seen_targets = 0
        steps = 0
        for start in range(0, len(order), batch_size):
            batch = [sequences[i] for i in order[start:start + batch_size]]
            loss, grads = loss_and_gradients(model, batch)
            targets = sum(len(s) - 1 for s in batch)
            weighted_loss += loss * targets
            seen_targets += targets
            if lr_schedule == "cosine":
                # decay lr to 10% of its initial value over the run
                frac = step_index / max(1, total_steps - 1)
                opt.lr = lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * frac)))
            opt.step(model, grads, grad_clip=grad_clip)
            step_index += 1
            steps += 1
        entry = {"epoch": epoch + 1,
                 "train_loss": weighted_loss / seen_targets,
                 "steps": steps}
        history.append(entry)
        if on_epoch is not None:
            on_epoch(entry)
    return history


# Default training configuration used by eval/run_eval.py and the CLI
# below, so both report the same deterministic metrics. The training
# model is smaller than the inference-demo model (d_model 16 vs 24,
# max_len 64 vs 256) because pure-Python backprop cost scales with
# vocab x d_model per target token; the corpus lines are ~14 tokens.
DEFAULT_TRAIN_CONFIG = {
    "num_merges": 160,
    "d_model": 16,
    "hidden": 32,
    "max_len": 64,
    "seed": 0,
    "epochs": 15,
    "lr": 0.01,
    "batch_size": 16,
    "grad_clip": 5.0,
    "held_out_every": 5,
    "lr_schedule": "cosine",
}


def train_on_corpus(lines, config=None):
    """Split, train tokenizer on the train split only, train the model.

    Returns (model, tokenizer, report) where report has before/after
    train and held-out metrics. Splitting before tokenizer training
    means held-out lines influence neither the merges nor the weights.
    """
    from .model import TinyTransformer
    from .tokenizer import BPETokenizer

    cfg = {**DEFAULT_TRAIN_CONFIG, **(config or {})}
    train_lines, held_lines = split_lines(lines, cfg["held_out_every"])
    tokenizer = BPETokenizer.train("\n".join(train_lines), cfg["num_merges"])
    train_seqs = [tokenizer.encode(ln) for ln in train_lines]
    held_seqs = [tokenizer.encode(ln) for ln in held_lines]
    model = TinyTransformer(vocab_size=tokenizer.vocab_size,
                            d_model=cfg["d_model"], hidden=cfg["hidden"],
                            max_len=cfg["max_len"], seed=cfg["seed"])
    before_held = evaluate(model, held_seqs)
    before_train = evaluate(model, train_seqs)
    history = train_model(model, train_seqs, epochs=cfg["epochs"],
                          lr=cfg["lr"], batch_size=cfg["batch_size"],
                          seed=cfg["seed"], grad_clip=cfg["grad_clip"],
                          lr_schedule=cfg.get("lr_schedule"))
    report = {
        "config": cfg,
        "train_lines": len(train_lines),
        "held_out_lines": len(held_lines),
        "vocab_size": tokenizer.vocab_size,
        "parameters": model.parameter_count(),
        "before": {"train": before_train, "held_out": before_held},
        "after": {"train": evaluate(model, train_seqs),
                  "held_out": evaluate(model, held_seqs)},
        "history": history,
        "train_sequences": train_seqs,
        "held_out_sequences": held_seqs,
    }
    return model, tokenizer, report


def main(argv=None):
    """CLI: train on a corpus file, report metrics, save checkpoints.

    Example:
      PYTHONPATH=src python3 -m tiny_inference.train \
          --corpus eval/corpus.txt --out checkpoint.json \
          --quantized-out checkpoint.int8.json
    """
    import argparse
    import json
    import os
    import time

    from .checkpoint import quantized_copy, save_checkpoint

    ap = argparse.ArgumentParser(prog="tiny_inference.train")
    ap.add_argument("--corpus", default=os.path.join(
        os.path.dirname(__file__), "corpus.txt"))
    ap.add_argument("--epochs", type=int,
                    default=DEFAULT_TRAIN_CONFIG["epochs"])
    ap.add_argument("--lr", type=float, default=DEFAULT_TRAIN_CONFIG["lr"])
    ap.add_argument("--seed", type=int, default=DEFAULT_TRAIN_CONFIG["seed"])
    ap.add_argument("--out", default=None, help="float checkpoint path")
    ap.add_argument("--quantized-out", default=None,
                    help="int8-quantized checkpoint path")
    args = ap.parse_args(argv)
    with open(args.corpus, encoding="utf-8") as fh:
        lines = fh.read().splitlines()
    start = time.perf_counter()
    model, tokenizer, report = train_on_corpus(
        lines, {"epochs": args.epochs, "lr": args.lr, "seed": args.seed})
    train_seconds = time.perf_counter() - start
    quantized = evaluate(quantized_copy(model),
                         report["held_out_sequences"])
    summary = {
        "config": report["config"],
        "train_lines": report["train_lines"],
        "held_out_lines": report["held_out_lines"],
        "vocab_size": report["vocab_size"],
        "parameters": report["parameters"],
        "train_seconds": round(train_seconds, 3),
        "before_held_out": report["before"]["held_out"],
        "after_train": report["after"]["train"],
        "after_held_out": report["after"]["held_out"],
        "quantized_held_out": quantized,
        "note": "synthetic templated corpus; held-out lines excluded "
                "from tokenizer and weight training",
    }
    metadata = {"config": report["config"],
                "held_out_perplexity": report["after"]["held_out"]["perplexity"],
                "corpus": "synthetic bundled corpus, stride split"}
    if args.out:
        save_checkpoint(args.out, model, tokenizer, metadata)
        summary["checkpoint"] = {"path": args.out,
                                 "bytes": os.path.getsize(args.out)}
    if args.quantized_out:
        save_checkpoint(args.quantized_out, model, tokenizer, metadata,
                        quantized=True)
        summary["quantized_checkpoint"] = {
            "path": args.quantized_out,
            "bytes": os.path.getsize(args.quantized_out)}
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
