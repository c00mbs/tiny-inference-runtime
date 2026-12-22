"""Byte-level BPE tokenizer trained from scratch (stdlib only).

Initial symbols are the 256 byte values, so any UTF-8 text round-trips
exactly (no <unk>). Training repeatedly merges the most frequent
adjacent pair; ties break lexicographically for determinism.
Symbols are stored internally as strings of latin-1 code points whose
ordinals equal the underlying bytes.
"""
from __future__ import annotations
from collections import Counter


class BPETokenizer:
    def __init__(self, merges=None):
        self.merges = list(merges or [])  # list[(str, str)] in learned order
        self._rebuild()

    def _rebuild(self):
        self.vocab = {chr(i): i for i in range(256)}
        for a, b in self.merges:
            self.vocab[a + b] = len(self.vocab)
        self._id_to_symbol = {i: s for s, i in self.vocab.items()}
        self._ranks = {pair: i for i, pair in enumerate(self.merges)}

    @property
    def vocab_size(self):
        return len(self.vocab)

    @classmethod
    def train(cls, text: str, num_merges: int = 200) -> "BPETokenizer":
        if num_merges < 0:
            raise ValueError("num_merges must be >= 0")
        symbols = [chr(b) for b in text.encode("utf-8")]
        merges = []
        for _ in range(num_merges):
            if len(symbols) < 2:
                break
            counts = Counter(zip(symbols, symbols[1:]))
            # most frequent; deterministic tie-break on the pair itself
            (a, b), count = max(counts.items(), key=lambda kv: (kv[1], kv[0]))
            if count < 2:
                break
            merges.append((a, b))
            merged, i = [], 0
            while i < len(symbols):
                if i < len(symbols) - 1 and symbols[i] == a and symbols[i + 1] == b:
                    merged.append(a + b)
                    i += 2
                else:
                    merged.append(symbols[i])
                    i += 1
            symbols = merged
        return cls(merges)

    def encode(self, text: str) -> list:
        symbols = [chr(b) for b in text.encode("utf-8")]
        while len(symbols) >= 2:
            pairs = [(self._ranks.get((symbols[i], symbols[i + 1]), None), i)
                     for i in range(len(symbols) - 1)]
            ranked = [(r, i) for r, i in pairs if r is not None]
            if not ranked:
                break
            best_rank = min(r for r, _ in ranked)
            a, b = self.merges[best_rank]
            merged, i = [], 0
            while i < len(symbols):
                if i < len(symbols) - 1 and symbols[i] == a and symbols[i + 1] == b:
                    merged.append(a + b)
                    i += 2
                else:
                    merged.append(symbols[i])
                    i += 1
            symbols = merged
        return [self.vocab[s] for s in symbols]

    def decode(self, ids) -> str:
        raw = bytearray()
        for i in ids:
            if i not in self._id_to_symbol:
                raise ValueError(f"unknown token id {i}")
            raw.extend(ord(c) for c in self._id_to_symbol[i])
        return raw.decode("utf-8")

    def token_bytes(self, token_id: int) -> bytes:
        return bytes(ord(c) for c in self._id_to_symbol[token_id])

    def to_dict(self):
        return {"merges": [[a.encode('latin-1').hex(), b.encode('latin-1').hex()]
                            for a, b in self.merges]}

    @classmethod
    def from_dict(cls, data):
        merges = [(bytes.fromhex(a).decode('latin-1'),
                   bytes.fromhex(b).decode('latin-1'))
                  for a, b in data["merges"]]
        return cls(merges)
