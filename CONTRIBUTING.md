# Contributing

Thanks for your interest in tiny-inference-runtime.

## Ground rules

- **Standard library only.** No new runtime dependencies. Dev tooling
  (pytest) stays in the test environment, not in `requirements.txt`.
- **Honest measurement.** Any performance or accuracy claim in a PR must
  come with the command that produced it and the measured output. Synthetic
  data must be labelled synthetic wherever it appears.
- **Tests import the real modules.** New behaviour needs a test under
  `tests/` that exercises the actual code path.

## Workflow

```bash
python -m pytest tests/ -q
python eval/run_eval.py
```

Keep changes small and focused, match the existing style (type hints where
they clarify, docstrings that state limits), and update `CHANGELOG.md` and
`docs/EVAL_RESULTS.md` when behaviour or measured numbers change.
