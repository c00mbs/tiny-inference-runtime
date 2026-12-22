# tiny-inference-runtime

A tiny LLM-style inference runtime implemented from scratch in pure
Python (standard library only): byte-level BPE tokenizer trained on a
bundled corpus, int8 per-channel weight quantization, a
transformer-like attention block with a KV cache, greedy/top-k
sampling, and a continuous-batching style scheduler with latency
accounting.

**The model weights are seeded random values — untrained.** Generated
text is meaningless by design. This project measures runtime
mechanics (quantization error, memory, throughput, cache speedup,
tokenizer behaviour, scheduling latency), not language-model quality.

## Problem

Inference runtimes hide a lot of machinery behind one `generate()`
call: tokenization, quantized weight storage, KV caching, sampling,
and request scheduling. This project rebuilds each piece at toy scale
with readable code and measured numbers, so the trade-offs (error vs
bytes, recompute vs cache, batching vs wait time) are visible instead
of asserted.

## Architecture

```
src/tiny_inference/
  tokenizer.py   byte-level BPE: train merges, encode, decode, serialize
  quantize.py    symmetric int8, per-row (per-channel) scales, error metrics
  model.py       1-layer causal attention + MLP block, KVCache,
                 forward_full (reference) vs forward_step (cached)
  sampling.py    greedy, temperature softmax, top-k
  scheduler.py   FIFO admission, max_batch slots, one token/tick/request,
                 tick + wall-clock latency accounting
  config.py      strict JSON config validation (unknown keys are errors)
  corpus.txt     bundled SYNTHETIC corpus for BPE training
  __main__.py    CLI demo (untrained weights; output is not meaningful text)
eval/            corpus copy, dataset manifest, run_eval.py
tests/           16 tests importing the real modules
docs/            METHODOLOGY.md, EVAL_RESULTS.md
```

Default model: vocab 416, d_model 24, hidden 48, max_len 256,
30,720 parameters. Single attention head, ReLU MLP, residual
connections, token + position embeddings, linear LM head.

The two execution paths must agree exactly: `forward_full` recomputes
the whole prefix (reference), `forward_step` computes only the new
position and reuses cached K/V. A test asserts logit equality to
1e-9 and identical greedy generations with and without cache.

## Quickstart

Requires Python ≥ 3.10. No runtime dependencies.

```bash
PYTHONPATH=src python3 -m tiny_inference --prompt "the shelf " --max-new-tokens 12

# tests and evaluation (pytest is a dev-only dependency)
pip install pytest
python3 -m pytest tests/ -q
python3 eval/run_eval.py
```

Library use:

```python
from tiny_inference import BPETokenizer, TinyTransformer, greedy, quantize_matrix

tok = BPETokenizer.train(open("eval/corpus.txt").read(), num_merges=160)
ids = tok.encode("the shelf records every product.")
assert tok.decode(ids) == "the shelf records every product."

model = TinyTransformer(vocab_size=tok.vocab_size, seed=0)
generated = model.generate(ids[:4], 16, greedy, use_cache=True)
q = quantize_matrix(model.head)   # int8 weights + per-row scales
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
| int8 quantization error (30,720 values) | max abs 0.00698436, mean abs 0.00117243, cosine 0.99998715 |
| Weight memory (serialized) | float32 122,880 B → int8 35,744 B (ratio 0.2909) |
| Generation throughput, KV cache, greedy | 893–914 tokens/s over 96 tokens |
| KV-cache speedup vs recompute | 10.4×–11.1× over 48 tokens, outputs identical |
| Scheduler (8 requests, max_batch 4, 16 tokens each) | 128 tokens, mean wait 6.0 ticks, 765–827 tokens/s |

Notes on honesty: memory is theoretical serialized size (4 B/value
float32 vs 1 B/value int8 + one float32 scale per row), not Python
object size — CPython floats are far larger. The int8 ratio is 0.29,
not 0.25, because per-row scales cost bytes, especially on narrow
matrices; that overhead is the real trade-off of per-channel scales.
Scheduler "batching" schedules and accounts for work on one thread;
it does not parallelise arithmetic, so its tokens/s is lower than
single-request generation (prompt prefill per request is included).

## Limits (read before believing anything)

- **Untrained random weights.** No text quality is claimed or
  measured. Quantization error is measured on weights, not on
  downstream task quality.
- **Synthetic corpus.** Template-generated sentences; compression
  numbers describe this corpus, not natural text.
- Single layer, single head, no layernorm, ReLU MLP. A teaching-scale
  block, not a competitive architecture.
- Pure Python arithmetic: hundreds of tokens/s at 30K parameters.
  Real runtimes vectorize and fuse; the point here is mechanism
  transparency.
- Quantization is weight-only symmetric int8 with float activations;
  no activation quantization, no int8 matmul kernel (dequantization
  is folded into the matvec scale).
- Scheduler is single-threaded and tick-based; latency in ticks is
  deterministic, wall-clock numbers vary with load.

## Design decisions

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
- **Stdlib only**: every algorithm is visible in the source.

## License

MIT — see `LICENSE`. Contributing: `CONTRIBUTING.md`. Security:
`SECURITY.md`. Changes: `CHANGELOG.md`.
