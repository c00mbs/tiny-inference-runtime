# Methodology — tiny-inference-runtime

## What is being measured, and what is not

This project measures inference-runtime mechanics: tokenizer
compression and correctness, int8 quantization error and memory,
generation throughput, KV-cache speedup, and scheduler latency. The
model is **untrained** (seeded random weights) and the corpus is
**synthetic**; no language-modelling quality is measured or claimed.

## Corpus and tokenizer

- `eval/corpus.txt` (identical copy bundled at
  `src/tiny_inference/corpus.txt`): 219 lines, 13,463 bytes of
  template-generated sentences (subject/verb/object/tail
  combinations) plus digit, punctuation, and unicode lines. Written
  for this project; not scraped text, no personal data. Manifest:
  `eval/dataset.json`.
- Byte-level BPE: initial symbols are the 256 byte values. Training
  repeatedly merges the most frequent adjacent pair (ties break
  lexicographically, so training is deterministic) for 160 merges →
  vocab 416.
- Compression is reported as bytes/token on the training corpus
  itself — an in-sample number, labelled as such. It will look
  better than on unseen text; the held-out check is round-trip
  correctness (exact decode of encode, including unicode and unseen
  words), which byte-level BPE guarantees structurally and the eval
  verifies on 4 samples.

## Model

One causal self-attention layer (single head, d_model 24) + ReLU MLP
(hidden 48), residual connections, token + position embeddings,
linear head over vocab 416, max_len 256, seed 0. 30,720 parameters.
Weights are Gaussian with 1/√fan-in scaling (embeddings 0.5,
positions 0.1). No training occurs anywhere in this repo.

## Quantization

Symmetric weight-only int8 with per-row (per-channel) scales:
scale_r = max|W[r]| / 127, stored integers in [−127, 127],
dequantization q·scale_r. Error is computed against the float
original over all 30,720 values: max/mean absolute error and cosine
similarity, aggregated and per matrix. Memory is theoretical
serialized size: float32 = 4 B/value; int8 = 1 B/value + 4 B scale
per row. Python object sizes are explicitly not used — they would
measure CPython, not the format.

## Throughput and cache speedup

- Throughput: greedy generation of 96 tokens from a fixed prompt
  ("the shelf records ", tokenized), KV cache on, wall-clock.
- Speedup: 48-token greedy generation with cache vs
  `forward_full` recomputing the entire prefix at every step. The
  eval asserts both paths produce identical token ids before
  reporting the ratio, so the baseline is verified-equivalent.
- Why the speedup is ~10–11× and not more: at this scale the LM head
  matvec (416×24) runs every token on both paths and dominates the
  cached path; the cache removes prefix attention/MLP recompute,
  which grows with sequence length. Longer sequences would show a
  larger ratio; that extrapolation is not claimed as measured.

## Scheduler

8 requests, max_batch 4, 16 new tokens each, arrivals staggered in
two waves of 4 (ticks 0 and 4). Each active request advances one
token per tick with its own KV cache; finished slots admit queued
requests on the next tick (continuous-batching admission pattern).
Latency is reported in deterministic ticks (wait, total) and
wall-clock tokens/s. Single-threaded: batching here is scheduling
and accounting, not parallel arithmetic, and per-request prompt
prefill is included in wall time — which is why scheduler tokens/s
trails single-request generation.

## Repetition and variance

Eval was run three times. Deterministic quantities (token counts,
quantization error, memory, tick latencies, generated ids) were
identical across runs. Wall-clock quantities varied substantially on
shared/virtualised CPU and are reported as ranges in
`docs/EVAL_RESULTS.md`; a single point estimate would overstate
precision.

## Reproducing

```bash
python3 -m pytest tests/ -q     # 16 tests
python3 eval/run_eval.py        # writes eval/results.json, prints summary
```
