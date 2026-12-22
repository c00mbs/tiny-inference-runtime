"""Symmetric int8 weight quantization with per-channel (per-row) scales.

Each output row r gets scale_r = max|W[r]| / 127. Stored values are
integers in [-127, 127]. Dequantization is q * scale_r. This is the
weight-only scheme used by small inference runtimes; activations stay
float. Error helpers compare against the float original honestly.
"""
from __future__ import annotations
import math
from dataclasses import dataclass


@dataclass
class QuantizedMatrix:
    qvalues: list      # list[list[int]] in [-127, 127]
    scales: list       # list[float], one per row
    rows: int
    cols: int

    @property
    def nbytes_int8(self):
        """Serialized size: 1 byte/value + one float32 scale per row."""
        return self.rows * self.cols + 4 * self.rows

    @property
    def nbytes_float32(self):
        return 4 * self.rows * self.cols

    def dequantize(self):
        return [[q * self.scales[r] for q in row]
                for r, row in enumerate(self.qvalues)]

    def matvec(self, x):
        if len(x) != self.cols:
            raise ValueError(f"expected vector of length {self.cols}")
        out = []
        for row, scale in zip(self.qvalues, self.scales):
            acc = 0.0
            for q, xv in zip(row, x):
                acc += q * xv
            out.append(acc * scale)
        return out


def quantize_matrix(matrix) -> QuantizedMatrix:
    if not matrix or not matrix[0]:
        raise ValueError("empty matrix")
    cols = len(matrix[0])
    if any(len(r) != cols for r in matrix):
        raise ValueError("ragged matrix")
    qvalues, scales = [], []
    for row in matrix:
        peak = max(abs(v) for v in row)
        scale = peak / 127.0 if peak > 0 else 1.0
        scales.append(scale)
        qvalues.append([max(-127, min(127, round(v / scale))) for v in row])
    return QuantizedMatrix(qvalues, scales, len(matrix), cols)


def quantization_error(original, quantized: QuantizedMatrix) -> dict:
    """Max/mean absolute error and cosine similarity vs the float matrix."""
    approx = quantized.dequantize()
    max_abs = 0.0
    sum_abs = 0.0
    dot = norm_a = norm_b = 0.0
    count = 0
    for row_o, row_a in zip(original, approx):
        for o, a in zip(row_o, row_a):
            err = abs(o - a)
            max_abs = max(max_abs, err)
            sum_abs += err
            dot += o * a
            norm_a += o * o
            norm_b += a * a
            count += 1
    cosine = dot / math.sqrt(norm_a * norm_b) if norm_a and norm_b else 1.0
    return {"max_abs_error": max_abs, "mean_abs_error": sum_abs / count,
            "cosine_similarity": cosine, "values": count}
