# Evaluation results — tiny-inference-runtime

Measured 2026-12-22 by running `python3 eval/run_eval.py` three times
(Python 3.12, shared/virtualised CPU). Deterministic metrics were
identical across all three runs; wall-clock metrics are ranges across
the three runs. Raw output of the latest run: `eval/results.json`.
Method: `docs/METHODOLOGY.md`.

Corpus is synthetic and templated. Mechanics sections use the
seeded-random untrained model; the training section trains by
gradient descent on a train split and measures held-out perplexity.
Held-out numbers describe generalisation across template
combinations, not natural-language quality.

## Training (full backprop, Adam, 15 epochs)

Split: every 5th line held out (176 train / 43 held-out lines),
tokenizer trained on the train split only. Model: vocab 416,
d_model 16, hidden 32, max_len 64, 16,384 matrix parameters + 32
bias values, seed 0. Adam lr 0.01 cosine-decayed to 10%, batch 16
lines, grad clip 5.0, 165 optimizer steps.

| metric | before training | after training |
|---|---|---|
| Held-out loss (624 target tokens) | 6.271947 | 0.909270 |
| Held-out perplexity | 529.507342 | 2.482511 |
| Held-out top-1 accuracy | 0.000000 | 0.668269 |
| Train loss (2,622 target tokens) | 6.259590 | 0.802321 |
| Train perplexity | 523.004432 | 2.230713 |
| Train top-1 accuracy | 0.002670 | 0.716247 |

Epoch 1 mean minibatch train loss 5.4027 → epoch 15: 0.8139
(minibatch losses measured before each update; final train loss
above is a full pass after training).

Greedy sample, prompt `"the shelf "`, 16 tokens:
`"loads the output during the daily count.latency "` — template
phrasing, with no space after the period because lines end at the
period and no sequence shows what follows one.

Training wall time (tokenizer + 15 epochs + before/after evals):
59.2–59.9 s across the three runs (shared CPU, load-dependent;
deterministic metrics identical).

## int8 quantization of the trained weights (quality delta)

All weight matrices quantized per-row int8 and dequantized; MLP
bias stays float.

| metric | float trained | int8 trained | delta |
|---|---|---|---|
| Held-out perplexity | 2.482511 | 2.486686 | +0.004175 (+0.17%) |
| Held-out loss | 0.909270 | 0.910951 | +0.001681 |
| Held-out top-1 accuracy | 0.668269 | 0.666667 | −0.001603 (1 token of 624) |
| Theoretical serialized size | 65,536 B | 20,416 B | ratio 0.3115 |

## Checkpoints

| checkpoint | JSON file size | reload held-out perplexity |
|---|---|---|
| Float | 352,563 B | 2.482511 (exact match, merges identical) |
| int8-quantized | 104,096 B | 2.486686 |

JSON text is larger than the theoretical serialized sizes above;
both are reported rather than conflated. Checkpoint artifacts are
written to a temp dir during eval and not committed; produce them
with `python3 -m tiny_inference.train --out checkpoint.json
--quantized-out checkpoint.int8.json`.

## Tokenizer (byte-level BPE, 160 merges, full corpus)

| metric | value |
|---|---|
| Vocab size | 416 |
| Corpus size | 13,463 bytes |
| Corpus tokens | 3,142 |
| Compression | 4.2849 bytes/token (in-sample, training corpus) |
| Held-out round-trip | exact on 4/4 samples (incl. unicode, unseen words) |
| Training time | 0.32 s (latest run; load-dependent) |

## int8 quantization (per-row scales, untrained model, all matrices)

| metric | value |
|---|---|
| Values quantized | 30,720 |
| Max abs error | 0.00698436 |
| Mean abs error | 0.00117243 |
| Cosine similarity vs float | 0.99998715 |
| Worst matrix | embed (max abs 0.00698436, mean abs 0.00211205) |

Per-matrix detail is in `eval/results.json`.

## Memory (theoretical serialized size, untrained model)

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
| Greedy generation, KV cache, 96 tokens | 897.57–957.29 tokens/s |
| KV-cache speedup vs prefix recompute, 48 tokens | 10.54–12.00× |
| Cached vs uncached outputs | identical (asserted in eval) |

## Scheduler (8 requests, max_batch 4, 16 tokens each)

| metric | value |
|---|---|
| Total generated tokens | 128 |
| Total ticks | 32 |
| Mean wait | 6.0 ticks |
| Mean total latency | 22.0 ticks |
| Wall-clock throughput | 717.05–867.01 tokens/s (range, 3 runs) |

Scheduler throughput trails single-request generation because it is
single-threaded and includes per-request prompt prefill; batching
here demonstrates admission/latency accounting, not parallelism.

## Tests

25 tests, all passing (2.52–2.68 s per run), including
KV-cache vs full-forward logit equality (1e-9), cache/no-cache
generation equality, tokenizer round-trip and serialization,
quantization error bounds, scheduler tick accounting, analytic
gradients vs finite differences for every parameter, training loss
reduction with bit-identical reruns, frozen-parameter training,
split disjointness, and float/quantized checkpoint round-trips with
bad-file rejection.
