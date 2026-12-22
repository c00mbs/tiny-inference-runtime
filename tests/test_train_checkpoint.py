import json
import math
import random

import pytest

from tiny_inference.checkpoint import (load_checkpoint, quantized_copy,
                                       save_checkpoint)
from tiny_inference.model import TinyTransformer
from tiny_inference.tokenizer import BPETokenizer
from tiny_inference.train import (PARAM_NAMES, evaluate, forward_all,
                                  loss_and_gradients, split_lines,
                                  train_model)


def _small_model(seed=1):
    return TinyTransformer(vocab_size=60, d_model=8, hidden=16,
                           max_len=32, seed=seed)


def test_forward_all_matches_forward_full():
    model = _small_model()
    ids = [3, 10, 25, 7, 42, 3]
    all_logits = forward_all(model, ids)
    assert len(all_logits) == len(ids)
    for a, b in zip(all_logits[-1], model.forward_full(ids)):
        assert abs(a - b) < 1e-9
    # every prefix agrees too, not just the full sequence
    for t in range(1, len(ids)):
        for a, b in zip(all_logits[t], model.forward_full(ids[:t + 1])):
            assert abs(a - b) < 1e-9


def test_gradients_match_finite_differences():
    model = _small_model()
    seqs = [[3, 10, 25, 7, 42], [9, 9, 1, 30]]
    _, grads = loss_and_gradients(model, seqs)
    assert set(grads) == set(PARAM_NAMES)
    rng = random.Random(0)
    eps = 1e-6
    for name in PARAM_NAMES:
        param = getattr(model, name)
        grad = grads[name]
        if isinstance(param[0], list):
            assert len(grad) == len(param)
            assert all(len(g) == len(p) for g, p in zip(grad, param))
            coords = [(rng.randrange(len(param)),
                       rng.randrange(len(param[0]))) for _ in range(10)]
        else:
            assert len(grad) == len(param)
            coords = [(None, rng.randrange(len(param))) for _ in range(8)]
        for r, c in coords:
            orig = param[r][c] if r is not None else param[c]
            if r is not None:
                param[r][c] = orig + eps
            else:
                param[c] = orig + eps
            loss_plus, _ = loss_and_gradients(model, seqs)
            if r is not None:
                param[r][c] = orig - eps
            else:
                param[c] = orig - eps
            loss_minus, _ = loss_and_gradients(model, seqs)
            if r is not None:
                param[r][c] = orig
            else:
                param[c] = orig
            finite_diff = (loss_plus - loss_minus) / (2 * eps)
            analytic = grad[r][c] if r is not None else grad[c]
            assert abs(finite_diff - analytic) < 1e-5, (
                f"{name}[{r}][{c}]: fd={finite_diff} analytic={analytic}")


def test_evaluate_uniform_head_gives_vocab_perplexity():
    model = _small_model()
    model.head = [[0.0] * model.d_model for _ in range(model.vocab_size)]
    result = evaluate(model, [[1, 2, 3, 4], [5, 6, 7]])
    assert result["target_tokens"] == 5
    assert abs(result["perplexity"] - model.vocab_size) < 1e-9
    assert abs(result["loss"] - math.log(model.vocab_size)) < 1e-12


def test_training_reduces_loss_and_is_deterministic():
    # repeated templated sequences: learnable structure, tiny model
    seqs = [[1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 7],
            [8, 2, 3, 9, 5, 6], [8, 2, 3, 9, 5, 7]] * 4
    outcomes = []
    for _ in range(2):
        model = _small_model(seed=2)
        before = evaluate(model, seqs)
        history = train_model(model, seqs, epochs=12, lr=0.01,
                              batch_size=4, seed=0)
        after = evaluate(model, seqs)
        assert len(history) == 12
        assert after["loss"] < before["loss"] - 0.5
        assert after["perplexity"] < before["perplexity"]
        outcomes.append((history, after, model.head[3][2]))
    # identical init + seed + data order => bit-identical results
    assert outcomes[0] == outcomes[1]


def test_training_can_freeze_parameters():
    model = _small_model(seed=3)
    frozen_before = [row[:] for row in model.wq]
    head_before = [row[:] for row in model.head]
    train_model(model, [[1, 2, 3, 4]] * 4, epochs=2, lr=0.01,
                batch_size=2, trainable=("embed", "head", "pos_embed"))
    assert model.wq == frozen_before
    assert model.head != head_before
    with pytest.raises(ValueError):
        train_model(model, [[1, 2]], epochs=1, trainable=("nope",))


def test_split_lines_disjoint_and_deterministic():
    lines = [f"line {i}" for i in range(20)] + ["", "  "]
    train, held = split_lines(lines, held_out_every=5)
    assert held == ["line 4", "line 9", "line 14", "line 19"]
    assert len(train) == 16
    assert not set(train) & set(held)
    assert split_lines(lines, 5) == (train, held)
    with pytest.raises(ValueError):
        split_lines(lines, held_out_every=1)


def _trained_tiny(tmp_path):
    tok = BPETokenizer.train("the shelf records the batch. " * 8,
                             num_merges=12)
    model = TinyTransformer(vocab_size=tok.vocab_size, d_model=8,
                            hidden=16, max_len=32, seed=0)
    seqs = [tok.encode("the shelf records the batch.")]
    train_model(model, seqs * 4, epochs=3, lr=0.01, batch_size=2)
    return model, tok, seqs


def test_checkpoint_roundtrip_exact(tmp_path):
    model, tok, seqs = _trained_tiny(tmp_path)
    path = tmp_path / "ckpt.json"
    save_checkpoint(path, model, tok, metadata={"epochs": 3})
    loaded, loaded_tok, metadata = load_checkpoint(path)
    assert metadata == {"epochs": 3}
    assert loaded_tok.merges == tok.merges
    assert loaded_tok.vocab_size == tok.vocab_size
    for name in ("embed", "pos_embed", "wq", "wk", "wv", "wo",
                 "w1", "w2", "head"):
        assert getattr(loaded, name) == getattr(model, name)
    assert loaded.bias1 == model.bias1
    assert evaluate(loaded, seqs) == evaluate(model, seqs)


def test_quantized_checkpoint_roundtrip_close_and_smaller(tmp_path):
    model, tok, seqs = _trained_tiny(tmp_path)
    float_path = tmp_path / "float.json"
    quant_path = tmp_path / "quant.json"
    save_checkpoint(float_path, model, tok)
    save_checkpoint(quant_path, model, tok, quantized=True)
    assert quant_path.stat().st_size < float_path.stat().st_size
    loaded, _, _ = load_checkpoint(quant_path)
    # loaded quantized model equals the in-memory quantized copy exactly
    expected = quantized_copy(model)
    for name in ("embed", "head", "w1"):
        assert getattr(loaded, name) == getattr(expected, name)
    assert loaded.bias1 == model.bias1  # bias is not quantized
    float_ppl = evaluate(model, seqs)["perplexity"]
    quant_ppl = evaluate(loaded, seqs)["perplexity"]
    assert abs(quant_ppl - float_ppl) / float_ppl < 0.05


def test_checkpoint_rejects_bad_files(tmp_path):
    model, tok, _ = _trained_tiny(tmp_path)
    path = tmp_path / "ckpt.json"
    save_checkpoint(path, model, tok)
    payload = json.loads(path.read_text())

    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({**payload, "format": "something-else"}))
    with pytest.raises(ValueError):
        load_checkpoint(bad)

    bad.write_text(json.dumps({**payload, "version": 99}))
    with pytest.raises(ValueError):
        load_checkpoint(bad)

    broken = json.loads(path.read_text())
    broken["weights"]["head"] = broken["weights"]["head"][:-1]
    bad.write_text(json.dumps(broken))
    with pytest.raises(ValueError):
        load_checkpoint(bad)

    # tokenizer vocab that disagrees with model dims
    other_tok = BPETokenizer.train("completely different text here",
                                   num_merges=3)
    mismatch = tmp_path / "mismatch.json"
    save_checkpoint(mismatch, model, other_tok)
    with pytest.raises(ValueError):
        load_checkpoint(mismatch)
