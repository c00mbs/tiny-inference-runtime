# Methodology — tiny-inference-runtime

## What is being measured, and what is not

Two things. (1) Inference-runtime mechanics on the seeded-random
untrained model: tokenizer compression and correctness, int8
quantization error and memory, generation throughput, KV-cache
speedup, scheduler latency. (2) Real gradient-descent training on a
train/held-out split of the corpus: held-out perplexity and top-1
accuracy before/after, the perplexity delta from int8-quantizing the
trained weights, and checkpoint save/load exactness.

The corpus is **synthetic and templated**. Held-out perplexity here
measures generalisation across unseen template combinations. It is
not evidence about natural-language modelling, and no such claim is
made anywhere in this repo.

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

One causal self-attention layer (single head) + ReLU MLP, residual
connections, token + position embeddings, linear head over vocab
416. Weights initialise Gaussian with 1/√fan-in scaling (embeddings
0.5, positions 0.1), seed 0.

- Inference-mechanics model: d_model 24, hidden 48, max_len 256,
  30,720 matrix parameters, untrained.
- Training model: d_model 16, hidden 32, max_len 64, 16,384 matrix
  parameters + 32 MLP-bias values. Smaller because pure-Python
  backprop cost per target token scales with vocab × d_model (the
  LM head forward, its transpose in the backward pass, and the head
  gradient outer product each touch every head weight per token).

## Training

- **Split first.** Lines are split deterministically by stride:
  every 5th line (indices 4, 9, 14, …) is held out → 176 train /
  43 held-out lines. The BPE tokenizer for training is trained on
  the train split only, so held-out lines influence neither merges
  nor weights. (The mechanics section's tokenizer is trained on the
  full corpus, as before; the two tokenizers are separate and both
  have vocab 416.)
- **Objective.** Mean next-token cross-entropy over positions
  t < T−1 of each line (2,622 train target tokens, 624 held-out).
  Perplexity = exp(mean NLL); accuracy = top-1 next-token accuracy
  over the same positions. Lines are independent sequences; there
  is no BOS/EOS token, so the first token of a line is never a
  target and the model never learns what follows a line-final
  period — visible in the greedy sample in `docs/EVAL_RESULTS.md`.
- **Backprop.** Hand-derived gradients for every parameter
  (embeddings, position embeddings, Wq/Wk/Wv/Wo, W1/W2, MLP bias, LM
  head), averaged over target tokens in the minibatch. Verified
  against central finite differences (eps 1e-6, sampled entries of
  every parameter, tolerance 1e-5) in
  `tests/test_train_checkpoint.py`. A `trainable=` option can freeze
  subsets; the eval trains all parameters.
- **Optimizer.** Adam (β 0.9/0.999, eps 1e-8, bias-corrected),
  lr 0.01 with cosine decay to 10% over the run, global-norm
  gradient clipping at 5.0, batch size 16 lines, 15 epochs
  (165 optimizer steps), seeded minibatch shuffle
  (`random.Random(seed + epoch)`). Fully deterministic: identical
  init, data, and seed give bit-identical metrics, which the eval's
  three runs confirm.
- **Before/after.** "Before" metrics are the same seeded init
  evaluated before any update — not a separate baseline model.

## Quantization and checkpoints

Symmetric weight-only int8 with per-row (per-channel) scales:
scale_r = max|W[r]| / 127, stored integers in [−127, 127],
dequantization q·scale_r. Error is computed against the float
original over all values: max/mean absolute error and cosine
similarity, aggregated and per matrix. Memory is theoretical
serialized size: float32 = 4 B/value; int8 = 1 B/value + 4 B scale
per row. Python object sizes are explicitly not used — they would
measure CPython, not the format.

For the trained model, quality delta is measured directly: every
weight matrix is quantized and dequantized (MLP bias stays float),
and held-out perplexity/accuracy are recomputed. This is the number
weight-error statistics alone cannot give.

Checkpoints are JSON (format `tiny-inference-checkpoint`, version
1): dims, tokenizer merges, weights (float, or int8 qvalues +
per-row scales), bias, metadata. Float checkpoints round-trip
exactly (Python json writes repr-precision floats); the eval
asserts reloaded held-out perplexity equals the in-memory value and
merges match. JSON text is not compact, so checkpoint file sizes
exceed theoretical serialized sizes; both are reported. Loading
validates format, version, matrix shapes, qvalue range, and
tokenizer/model vocab agreement, and raises `ValueError` otherwise.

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
quantization error, memory, tick latencies, generated ids, and all
training metrics — losses, perplexities, accuracies, checkpoint
sizes) were identical across runs. Wall-clock quantities (throughput,
speedup, scheduler tokens/s, training seconds) varied on
shared/virtualised CPU and are reported as ranges in
`docs/EVAL_RESULTS.md`; a single point estimate would overstate
precision.

## Reproducing

```bash
python3 -m pytest tests/ -q     # 25 tests
python3 eval/run_eval.py        # writes eval/results.json, prints summary
PYTHONPATH=src python3 -m tiny_inference.train --out checkpoint.json
```
