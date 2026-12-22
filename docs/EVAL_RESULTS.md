# Evaluation results — tiny-inference-runtime

Measured 2026-12-22 by running `python3 eval/run_eval.py` three times
(Python 3.12, shared/virtualised CPU). Deterministic metrics were
identical across all three runs; wall-clock metrics are ranges across
the three runs. Raw output of the latest run: `eval/results.json`.
Method: `docs/METHODOLOGY.md`.

Corpus is synthetic; model weights are seeded random and untrained.
These numbers describe runtime mechanics, not model quality.

## Tokenizer (byte-level BPE, 160 merges)

| metric | value |
|---|---|
| Vocab size | 416 |
| Corpus size | 13,463 bytes |
| Corpus tokens | 3,142 |
| Compression | 4.2849 bytes/token (in-sample, training corpus) |
| Held-out round-trip | exact on 4/4 samples (incl. unicode, unseen words) |
| Training time | ~0.30 s (latest run; load-dependent) |

## int8 quantization (per-row scales, all weight matrices)

| metric | value |
|---|---|
| Values quantized | 30,720 |
| Max abs error | 0.00698436 |
| Mean abs error | 0.00117243 |
| Cosine similarity vs float | 0.99998715 |
| Worst matrix | embed (max abs 0.00698436, mean abs 0.00211205) |

Per-matrix detail is in `eval/results.json`.

## Memory (theoretical serialized size)

| format | bytes |
|---|---|
| float32 (4 B/value) | 122,880 |
| int8 (1 B/value + float32 scale/row) | 35,744 |
| Ratio int8 / float32 | 0.2909 |

The ratio exceeds the naive 0.25 because per-row scales add 4 bytes
per row; on narrow matrices (24 columns) that overhead is material.
That is the measured cost of per-channel scaling at this size.

## Throughput and KV cache

| metric | range across 3 runs |
|---|---|
| Greedy generation, KV cache, 96 tokens | 893.35–914.11 tokens/s |
| KV-cache speedup vs prefix recompute, 48 tokens | 10.38×–11.12× |
| Cached vs uncached outputs | identical (asserted in eval) |

## Scheduler (8 requests, max_batch 4, 16 tokens each)

| metric | value |
|---|---|
| Total generated tokens | 128 |
| Total ticks | 32 |
| Mean wait | 6.0 ticks |
| Mean total latency | 22.0 ticks |
| Wall-clock throughput | 765.11–826.82 tokens/s (range, 3 runs) |

Scheduler throughput trails single-request generation because it is
single-threaded and includes per-request prompt prefill; batching
here demonstrates admission/latency accounting, not parallelism.

## Tests

16 tests, all passing in each run (~1.25–1.29 s per run), including
KV-cache vs full-forward logit equality (1e-9), cache/no-cache
generation equality, tokenizer round-trip and serialization,
quantization error bounds, and scheduler tick accounting.
