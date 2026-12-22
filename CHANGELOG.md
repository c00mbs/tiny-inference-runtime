# Changelog

All notable changes to tiny-inference-runtime are documented here.
Format follows Keep a Changelog; versions follow Semantic Versioning.

## Unreleased
- Quantization parity harness (`parity.py`): vector/matrix/model float-vs-int8 agreement with tolerance verdicts and greedy-divergence detection.

## [0.2.0] - 2026-12-22

### Added
- Real training (`tiny_inference.train`): hand-derived full
  backpropagation for every parameter (embeddings, attention, MLP,
  LM head, bias), Adam with cosine LR decay and global-norm gradient
  clipping, deterministic seeded minibatch shuffling, optional
  frozen-parameter subsets, next-token perplexity/accuracy evaluation,
  and a deterministic train/held-out line split applied before
  tokenizer training. Analytic gradients are verified against finite
  differences in the test suite.
- Checkpoints (`tiny_inference.checkpoint`): versioned JSON save/load
  for model + tokenizer, float (exact round-trip) or int8-quantized
  weights, with format/shape/vocab validation on load;
  `quantized_copy` for measuring quantization quality delta.
- Training CLI (`python3 -m tiny_inference.train`) that trains on the
  bundled corpus, reports before/after held-out metrics and the
  quantized-weights delta, and writes float/quantized checkpoints;
  `--checkpoint` flag on the generation CLI to run a trained model.
- Eval training section: held-out perplexity 529.51 → 2.48 and top-1
  accuracy 0.000 → 0.668 after 15 epochs on the synthetic corpus
  (176 train / 43 held-out lines); int8-quantized trained weights at
  held-out perplexity 2.49 (+0.17%); checkpoint reload exactness and
  sizes. Deterministic metrics identical across three eval runs.
- 9 new tests (25 total): gradient check, forward-all vs reference
  equality, uniform-head perplexity, deterministic loss reduction,
  frozen parameters, split disjointness, checkpoint round-trips and
  bad-file rejection.

### Changed
- README, methodology, and evaluation docs rewritten to cover both
  inference mechanics (untrained model) and training, with the
  synthetic/templated limits stated for both.
- `eval/dataset.json` manifest updated for the held-out training
  split.

## [0.1.0] - 2026-12-22

### Added
- Initial release: complete from-scratch implementation, test suite,
  synthetic-data evaluation harness with measured results, methodology
  and evaluation documentation, CI workflow, and Dockerfile.
