# tiny-inference-runtime

A tiny LLM-style inference **and training** runtime implemented from
scratch in pure Python (standard library only): byte-level BPE
tokenizer, full-backpropagation gradient-descent training with Adam,
checkpoint save/load, int8 per-channel weight quantization, a
transformer-like attention block with a KV cache, greedy/top-k
sampling, and a continuous-batching style scheduler with latency
accounting.

Two measured parts: (1) inference mechanics on the seeded-random
untrained model (quantization error, memory, throughput, cache
speedup, tokenizer behaviour, scheduling latency); (2) real training
on a train/held-out split of the bundled synthetic corpus, with
held-out perplexity before/after and the perplexity delta of
int8-quantizing the trained weights. The corpus is templated, so the
perplexity numbers show the training machinery generalises across
held-out template combinations — they are not a natural-language
quality claim.

## Problem

Inference runtimes hide a lot of machinery behind one `generate()`
call: tokenization, quantized weight storage, KV caching, sampling,
and request scheduling — and behind training, a backward pass nobody
sees. This project rebuilds each piece at toy scale with readable
code and measured numbers, so the trade-offs (error vs bytes,
recompute vs cache, batching vs wait time, float vs int8 quality)
are visible instead of asserted.

## Architecture

```
src/tiny_inference/
  tokenizer.py   byte-level BPE: train merges, encode, decode, serialize
  train.py       full backprop (all parameters), Adam, grad clipping,
                 cosine LR decay, perplexity eval, train/held-out split
  checkpoint.py  JSON checkpoint save/load (float exact, or int8
                 quantized), quantized_copy for quality-delta checks
  quantize.py    symmetric int8, per-row (per-channel) scales, error metrics
  model.py       1-layer causal attention + MLP block, KVCache,
                 forward_full (reference) vs forward_step (cached)
  sampling.py    greedy, temperature softmax, top-k
  scheduler.py   FIFO admission, max_batch slots, one token/tick/request,
                 tick + wall-clock latency accounting
  config.py      strict JSON config validation (unknown keys are errors)
  corpus.txt     bundled SYNTHETIC corpus for BPE/training
  __main__.py    CLI demo (untrained seeded model, or --checkpoint)
eval/            corpus copy, dataset manifest, run_eval.py
tests/           25 tests importing the real modules
docs/            METHODOLOGY.md, EVAL_RESULTS.md
```

Default inference model: vocab 416, d_model 24, hidden 48,
max_len 256, 30,720 matrix parameters. Training model (smaller,
because pure-Python backprop cost scales with vocab × d_model per
target token): vocab 416, d_model 16, hidden 32, max_len 64, 16,384
matrix parameters + 32 bias values. Single attention head, ReLU MLP,
residual connections, token + position embeddings, linear LM head.

The two execution paths must agree exactly: `forward_full` recomputes
the whole prefix (reference), `forward_step` computes only the new
position and reuses cached K/V. A test asserts logit equality to
1e-9 and identical greedy generations with and without cache. The
hand-derived training gradients are verified against finite
differences for every parameter matrix (test tolerance 1e-5).

## Quickstart

Requires Python ≥ 3.10. No runtime dependencies.

```bash
PYTHONPATH=src python3 -m tiny_inference --prompt "the shelf " --max-new-tokens 12

# train on the bundled corpus, save float + int8 checkpoints, then generate
PYTHONPATH=src python3 -m tiny_inference.train \
    --out checkpoint.json --quantized-out checkpoint.int8.json
PYTHONPATH=src python3 -m tiny_inference --checkpoint checkpoint.json \
    --prompt "the shelf " --max-new-tokens 16

# tests and evaluation (pytest is a dev-only dependency)
pip install pytest
python3 -m pytest tests/ -q
python3 eval/run_eval.py
```

Library use:

```python
from tiny_inference import (BPETokenizer, TinyTransformer, greedy,
                            quantize_matrix, train_on_corpus, evaluate,
                            quantized_copy, save_checkpoint, load_checkpoint)

tok = BPETokenizer.train(open("eval/corpus.txt").read(), num_merges=160)
ids = tok.encode("the shelf records every product.")
assert tok.decode(ids) == "the shelf records every product."

model = TinyTransformer(vocab_size=tok.vocab_size, seed=0)
generated = model.generate(ids[:4], 16, greedy, use_cache=True)
q = quantize_matrix(model.head)   # int8 weights + per-row scales

# split-first training: held-out lines touch neither merges nor weights
lines = open("eval/corpus.txt").read().splitlines()
trained, train_tok, report = train_on_corpus(lines)
print(report["before"]["held_out"]["perplexity"],
      report["after"]["held_out"]["perplexity"])
save_checkpoint("checkpoint.json", trained, train_tok)
```

## Measured results

From `python3 eval/run_eval.py`, three runs on 2026-12-22
(Python 3.12, shared/virtualised CPU; deterministic metrics identical
each run, timings reported as ranges). Full method in
`docs/METHODOLOGY.md`, full table in `docs/EVAL_RESULTS.md`.

| measurement | result |
|---|---|
| Tokenizer vocab / merges | 416 / 160 |
| Corpus compression | 13,463 bytes → 3,142 tokens (4.2849 bytes/token) |
| Held-out round-trip (incl. unicode, unseen words) | exact, 4/4 samples |
| int8 quantization error, untrained (30,720 values) | max abs 0.00698436, mean abs 0.00117243, cosine 0.99998715 |
| Weight memory, untrained (serialized) | float32 122,880 B → int8 35,744 B (ratio 0.2909) |
| Generation throughput, KV cache, greedy | 897.57–957.29 tokens/s over 96 tokens |
| KV-cache speedup vs recompute | 10.54–12.00× over 48 tokens, outputs identical |
| Scheduler (8 requests, max_batch 4, 16 tokens each) | 128 tokens, mean wait 6.0 ticks, 717.05–867.01 tokens/s |
| Training split | 176 train / 43 held-out lines; tokenizer trained on train split only |
| Held-out perplexity, before → after training | 529.51 → 2.48 (624 target tokens) |
| Held-out top-1 accuracy, before → after | 0.000 → 0.668 |
| Train perplexity after training | 2.23 (2,622 target tokens) |
| int8-quantized trained weights, held-out perplexity | 2.49 (delta +0.0042, +0.17%) |
| Checkpoint JSON size, float → int8 | 352,563 B → 104,096 B (float reload exact) |
| Training wall time (15 epochs, incl. tokenizer + evals) | 59.2–59.9 s (load-dependent) |

Greedy sample from the trained model, prompt `"the shelf "`:
`"loads the output during the daily count.latency "` — templated
corpus phrasing, including the missing space after the period (lines
end at the period, so the model never saw what follows one inside a
line). Reported as-is.

Notes on honesty: memory is theoretical serialized size (4 B/value
float32 vs 1 B/value int8 + one float32 scale per row), not Python
object size — CPython floats are far larger. The int8 ratio is 0.29,
not 0.25, because per-row scales cost bytes, especially on narrow
matrices; that overhead is the real trade-off of per-channel scales.
Checkpoint files are JSON text, so their byte sizes are larger than
the theoretical serialized sizes; both are reported in the eval.
Scheduler "batching" schedules and accounts for work on one thread;
it does not parallelise arithmetic, so its tokens/s is lower than
single-request generation (prompt prefill per request is included).

## Quantization parity

`parity.py` gates int8 against the float reference in output space, not
just weight space: per-vector agreement (max/mean error, cosine, argmax,
top-k overlap, softmax KL), float-vs-int8 matvec over basis + seeded
Gaussian probes, and end-to-end model parity (logits + greedy-generation
divergence step) with an explicit pass/fail verdict against caller-set
tolerances. Measured on a seeded small model (vocab 64, d_model 16):
head-matrix parity min cosine 0.99999, argmax agreement 1.0, compression
3.2x; model parity worst logit error 0.028, argmax/top-5 agreement 1.0,
greedy parity on all 3 probe prompts.

## Limits (read before believing anything)

- **Synthetic templated corpus.** Held-out perplexity 2.48 measures
  generalisation across unseen subject/verb/object/tail
  combinations of a template, not English. Compression numbers
  likewise describe this corpus, not natural text.
- **Untrained demo path.** Without `--checkpoint`, the CLI model is
  seeded random and its output is meaningless by design.
- Single layer, single head, no layernorm, ReLU MLP. A teaching-scale
  block, not a competitive architecture.
- Pure Python arithmetic: hundreds of tokens/s at 30K parameters,
  and training is minutes-scale under load. Real runtimes vectorize
  and fuse; the point here is mechanism transparency.
- Quantization is weight-only symmetric int8 with float activations;
  no activation quantization, no int8 matmul kernel (dequantization
  is folded into the matvec scale). The MLP bias (32 values) is not
  quantized.
- Scheduler is single-threaded and tick-based; latency in ticks is
  deterministic, wall-clock numbers vary with load.

## Design decisions

- **Split before tokenizer training.** Held-out lines influence
  neither the BPE merges nor the weights; byte-level BPE still
  encodes them exactly. The split is a deterministic stride (every
  5th line), so it is reproducible and spread across the corpus's
  subject blocks.
- **Full backprop, finite-difference checked.** Every parameter
  (embeddings, attention, MLP, head, bias) is trained; a test
  compares analytic gradients to central finite differences so a
  sign error cannot hide behind a falling loss. A `trainable=`
  option can freeze subsets (e.g. head + embeddings only).
- **Byte-level BPE** (256 initial symbols) so any UTF-8 text
  round-trips exactly with no `<unk>` token; merges are learned by
  pair frequency with deterministic tie-breaking.
- **Per-row scales** over a single global scale: slightly more bytes,
  much lower error when row magnitudes differ (embedding rows are
  the worst case here, max abs error 0.00698).
- **Reference vs cached paths both kept** and asserted equal, so the
  cache speedup number is measured against a verified-identical
  baseline, not a strawman.
- **Strict config validation**: unknown keys, wrong types, and
  inconsistent vocab/merges are errors before any compute runs.
  Checkpoint loading likewise validates format, version, shapes,
  qvalue range, and tokenizer/model vocab agreement.
- **Stdlib only**: every algorithm is visible in the source.

## License

Proprietary — versions released on or before December 23, 2026 were MIT-licensed (copies lawfully obtained remain under MIT); all later versions, builds, and add-ons are proprietary. See `LICENSE`. Contributing: `CONTRIBUTING.md`. Security:
`SECURITY.md`. Changes: `CHANGELOG.md`.
