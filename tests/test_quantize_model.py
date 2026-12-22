import math
import pytest
from tiny_inference.model import KVCache, TinyTransformer, matvec
from tiny_inference.quantize import quantize_matrix, quantization_error
from tiny_inference.sampling import greedy, make_sampler, softmax, top_k_sample
import random


def test_quantize_roundtrip_error_small():
    matrix = [[0.5, -0.25, 0.1], [2.0, -1.0, 0.0]]
    q = quantize_matrix(matrix)
    assert all(-127 <= v <= 127 for row in q.qvalues for v in row)
    err = quantization_error(matrix, q)
    assert err["cosine_similarity"] > 0.999
    assert err["max_abs_error"] <= max(q.scales) / 2 + 1e-12
    assert q.nbytes_int8 < q.nbytes_float32


def test_quantized_matvec_close_to_float():
    rng = random.Random(0)
    matrix = [[rng.gauss(0, 0.3) for _ in range(16)] for _ in range(8)]
    x = [rng.gauss(0, 1) for _ in range(16)]
    exact = matvec(matrix, x)
    approx = quantize_matrix(matrix).matvec(x)
    for a, b in zip(exact, approx):
        assert abs(a - b) < 0.05


def test_quantize_rejects_ragged():
    with pytest.raises(ValueError):
        quantize_matrix([[1.0], [1.0, 2.0]])


def test_kv_cache_matches_full_forward():
    model = TinyTransformer(vocab_size=300, d_model=16, hidden=32, seed=3)
    ids = [10, 42, 7, 199, 3, 88]
    full = model.forward_full(ids)
    cache = KVCache()
    stepped = None
    for tid in ids:
        stepped = model.forward_step(tid, cache)
    assert len(cache) == len(ids)
    for a, b in zip(full, stepped):
        assert abs(a - b) < 1e-9


def test_generate_cache_and_no_cache_agree():
    model = TinyTransformer(vocab_size=300, d_model=16, hidden=32, seed=4)
    a = model.generate([5, 6, 7], 12, greedy, use_cache=True)
    b = model.generate([5, 6, 7], 12, greedy, use_cache=False)
    assert a == b and len(a) == 12


def test_sampling():
    assert greedy([0.1, 2.0, -1.0]) == 1
    probs = softmax([1.0, 1.0])
    assert probs == [0.5, 0.5]
    rng = random.Random(0)
    picks = {top_k_sample([10.0, 0.0, 0.0], k=1, rng=rng) for _ in range(20)}
    assert picks == {0}
    sampler = make_sampler("top_k", k=3, seed=1)
    assert 0 <= sampler([0.0, 1.0, 2.0]) < 3
    with pytest.raises(ValueError):
        make_sampler("beam")
    with pytest.raises(ValueError):
        softmax([1.0], temperature=0)
