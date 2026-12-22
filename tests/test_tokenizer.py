import os
import pytest
from tiny_inference.tokenizer import BPETokenizer

CORPUS = os.path.join(os.path.dirname(__file__), "..", "eval", "corpus.txt")


@pytest.fixture(scope="module")
def tokenizer():
    with open(CORPUS, encoding="utf-8") as fh:
        return BPETokenizer.train(fh.read(), num_merges=160)


def test_vocab_size(tokenizer):
    assert tokenizer.vocab_size == 256 + len(tokenizer.merges)
    assert len(tokenizer.merges) == 160


def test_roundtrip_including_unicode_and_unseen(tokenizer):
    samples = ["the shelf records every product.",
               "Order 999: $1,234.56 — café 🐝 naïve!",
               "", "a", "zzzz qqqq unseen words 12345"]
    for s in samples:
        assert tokenizer.decode(tokenizer.encode(s)) == s


def test_compression_on_corpus(tokenizer):
    with open(CORPUS, encoding="utf-8") as fh:
        text = fh.read()
    ids = tokenizer.encode(text)
    assert len(ids) < len(text.encode("utf-8")) * 0.75


def test_training_deterministic():
    text = "the cat sat on the mat. the cat sat again. " * 20
    a = BPETokenizer.train(text, num_merges=20)
    b = BPETokenizer.train(text, num_merges=20)
    assert a.merges == b.merges
    assert a.encode("the cat") == b.encode("the cat")


def test_serialization_roundtrip(tokenizer):
    clone = BPETokenizer.from_dict(tokenizer.to_dict())
    s = "the runtime measures the latency."
    assert clone.encode(s) == tokenizer.encode(s)
    with pytest.raises(ValueError):
        tokenizer.decode([10 ** 9])
