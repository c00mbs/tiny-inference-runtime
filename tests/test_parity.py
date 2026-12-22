import pytest

from tiny_inference import TinyTransformer
from tiny_inference.parity import (greedy_divergence, matrix_parity,
                                   model_parity, probe_vectors,
                                   vector_parity)


def small_model():
    return TinyTransformer(vocab_size=64, d_model=16, hidden=32,
                           max_len=32, seed=3)


def test_vector_parity_identical():
    report = vector_parity([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], top_k=2)
    assert report["max_abs_error"] == 0.0
    assert report["cosine_similarity"] == pytest.approx(1.0)
    assert report["argmax_agree"] is True
    assert report["top_k_overlap"] == 1.0
    assert report["kl_softmax"] == pytest.approx(0.0, abs=1e-12)


def test_vector_parity_detects_argmax_flip():
    report = vector_parity([3.0, 1.0], [1.0, 3.0], top_k=1)
    assert report["argmax_agree"] is False
    assert report["top_k_overlap"] == 0.0
    assert report["kl_softmax"] > 0


def test_vector_parity_rejects_mismatch():
    with pytest.raises(ValueError):
        vector_parity([1.0], [1.0, 2.0])


def test_probe_vectors_basis_plus_random_deterministic():
    probes = probe_vectors(4, n_random=3, seed=1)
    assert len(probes) == 7
    assert probes[0] == [1.0, 0.0, 0.0, 0.0]
    assert probes == probe_vectors(4, n_random=3, seed=1)


def test_matrix_parity_int8_close_and_compressed():
    model = small_model()
    report = matrix_parity(model.head)
    assert report["n_probes"] == 16 + 16  # basis + default random
    assert report["min_cosine_similarity"] > 0.999
    assert report["argmax_agreement_rate"] == 1.0
    assert report["compression_ratio"] > 3.0
    assert report["worst_max_abs_error"] < 0.05


def test_matrix_parity_zero_matrix_is_exact():
    report = matrix_parity([[0.0, 0.0], [0.0, 0.0]])
    assert report["worst_max_abs_error"] == 0.0


def test_model_parity_passes_default_tolerances():
    report = model_parity(small_model(), [[1, 2, 3], [5, 5, 5, 5],
                                          [10, 20, 30]])
    assert report["passed"], report["failure_reasons"]
    assert report["argmax_agreement_rate"] == 1.0
    assert report["greedy_parity_rate"] == 1.0
    assert report["worst_max_logit_error"] < 0.5


def test_model_parity_strict_tolerance_fails_with_reason():
    report = model_parity(small_model(), [[1, 2, 3]],
                          tolerances={"max_logit_error": 1e-9})
    assert not report["passed"]
    assert "worst_max_logit_error exceeds tolerance" in \
        report["failure_reasons"]


def test_greedy_divergence_none_for_same_model():
    model = small_model()
    assert greedy_divergence(model, model, [1, 2, 3],
                             max_new_tokens=8) is None


def test_model_parity_rejects_empty_prompts():
    with pytest.raises(ValueError):
        model_parity(small_model(), [])
