#!/usr/bin/env python3
"""Measured evaluation. Corpus is SYNTHETIC bundled text.

Two parts: (1) inference mechanics on the seeded-random untrained
model (quantization error, throughput, memory, cache speedup,
tokenizer behaviour); (2) real gradient-descent training on a
train/held-out line split (tokenizer trained on the train split
only), held-out perplexity before/after, int8-quantized trained
weights' perplexity delta, and checkpoint save/load exactness.
Held-out perplexity on templated synthetic text shows the training
machinery generalises across template combinations; it is not a
natural-language quality claim.
Writes eval/results.json and prints a summary.
"""
import json
import math
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from tiny_inference.config import load_config  # noqa: E402
from tiny_inference.model import TinyTransformer  # noqa: E402
from tiny_inference.quantize import quantize_matrix, quantization_error  # noqa: E402
from tiny_inference.sampling import greedy  # noqa: E402
from tiny_inference.scheduler import BatchScheduler, Request  # noqa: E402
from tiny_inference.tokenizer import BPETokenizer  # noqa: E402
from tiny_inference.checkpoint import (load_checkpoint,  # noqa: E402
                                       quantized_copy, save_checkpoint)
from tiny_inference.train import evaluate, train_on_corpus  # noqa: E402

HERE = os.path.dirname(__file__)


def timed(fn):
    start = time.perf_counter()
    result = fn()
    return result, time.perf_counter() - start


def run():
    cfg = load_config(os.path.join(HERE, "..", "config.example.json"))
    with open(os.path.join(HERE, "corpus.txt"), encoding="utf-8") as fh:
        corpus = fh.read()
    tok, train_s = timed(lambda: BPETokenizer.train(corpus, cfg["num_merges"]))
    corpus_ids = tok.encode(corpus)
    held_out = [
        "the shelf records every product before the morning report.",
        "Order 999: $1,234.56 — café 🐝 naïve!",
        "zzzz qqqq unseen words 12345",
        "the runtime measures the latency and reports the number honestly.",
    ]
    roundtrip_ok = all(tok.decode(tok.encode(s)) == s for s in held_out)

    model = TinyTransformer(vocab_size=cfg["vocab_size"], d_model=cfg["d_model"],
                            hidden=cfg["hidden"], max_len=cfg["max_len"],
                            seed=cfg["seed"])
    # --- quantization error + memory, aggregated over every weight matrix
    per_matrix, total_values = {}, 0
    weighted_abs, max_abs = 0.0, 0.0
    dot = norm_a = norm_b = 0.0
    bytes_f32 = bytes_i8 = 0
    for name, matrix in model.weight_matrices().items():
        q = quantize_matrix(matrix)
        err = quantization_error(matrix, q)
        per_matrix[name] = {k: (round(v, 8) if isinstance(v, float) else v)
                            for k, v in err.items()}
        weighted_abs += err["mean_abs_error"] * err["values"]
        max_abs = max(max_abs, err["max_abs_error"])
        total_values += err["values"]
        approx = q.dequantize()
        for row_o, row_a in zip(matrix, approx):
            for o, a in zip(row_o, row_a):
                dot += o * a; norm_a += o * o; norm_b += a * a
        bytes_f32 += q.nbytes_float32
        bytes_i8 += q.nbytes_int8
    quant = {
        "values": total_values,
        "max_abs_error": round(max_abs, 8),
        "mean_abs_error": round(weighted_abs / total_values, 8),
        "cosine_similarity": round(dot / math.sqrt(norm_a * norm_b), 8),
        "per_matrix": per_matrix,
    }
    memory = {"float32_bytes": bytes_f32, "int8_bytes": bytes_i8,
              "ratio_int8_over_float32": round(bytes_i8 / bytes_f32, 4),
              "note": "theoretical serialized size (4 B/value vs 1 B/value + "
                      "float32 scale per row), not Python object size"}

    prompt = tok.encode("the shelf records ")
    # --- tokens/sec with KV cache (greedy, 96 tokens)
    generated, gen_s = timed(lambda: model.generate(prompt, 96, greedy, use_cache=True))
    throughput = {"tokens": 96, "seconds": round(gen_s, 4),
                  "tokens_per_second": round(96 / gen_s, 2)}
    # --- cache speedup: same generation, prefix recomputed each step
    n = 48
    cached, cached_s = timed(lambda: model.generate(prompt, n, greedy, use_cache=True))
    uncached, uncached_s = timed(lambda: model.generate(prompt, n, greedy, use_cache=False))
    assert cached == uncached, "cache path diverged from reference path"
    cache = {"tokens": n, "cached_seconds": round(cached_s, 4),
             "uncached_seconds": round(uncached_s, 4),
             "speedup": round(uncached_s / cached_s, 2),
             "outputs_identical": True}
    # --- scheduler: 8 requests, max_batch=4, 16 tokens each
    sched = BatchScheduler(model, max_batch=cfg["max_batch"])
    for i in range(8):
        sched.submit(Request(f"req-{i}", tok.encode("the runtime ") ,
                             max_new_tokens=16, arrival_tick=i // 4 * 4))
    _results, summary = sched.run()
    scheduler = {k: (round(v, 4) if isinstance(v, float) else v)
                 for k, v in summary.items()}


    # --- real training: split lines first, tokenizer on train split only
    (trained, train_tok, report), training_s = timed(
        lambda: train_on_corpus(corpus.splitlines()))
    held_seqs = report["held_out_sequences"]
    quant_model = quantized_copy(trained)
    quant_held = evaluate(quant_model, held_seqs)
    # checkpoint round-trip in a temp dir (artifacts not committed)
    with tempfile.TemporaryDirectory() as tmp:
        float_path = os.path.join(tmp, "checkpoint.json")
        quant_path = os.path.join(tmp, "checkpoint.int8.json")
        meta = {"config": report["config"]}
        save_checkpoint(float_path, trained, train_tok, meta)
        save_checkpoint(quant_path, trained, train_tok, meta, quantized=True)
        reloaded, reloaded_tok, _ = load_checkpoint(float_path)
        reloaded_quant, _, _ = load_checkpoint(quant_path)
        checkpoint = {
            "float_json_bytes": os.path.getsize(float_path),
            "quantized_json_bytes": os.path.getsize(quant_path),
            "float_reload_held_out_perplexity": round(
                evaluate(reloaded, held_seqs)["perplexity"], 6),
            "float_reload_exact": (
                evaluate(reloaded, held_seqs)["perplexity"]
                == report["after"]["held_out"]["perplexity"]
                and reloaded_tok.merges == train_tok.merges),
            "quantized_reload_held_out_perplexity": round(
                evaluate(reloaded_quant, held_seqs)["perplexity"], 6),
            "note": "JSON checkpoint sizes; theoretical int8 size is "
                    "1 byte/value + float32 scale/row (see memory)",
        }
    # theoretical serialized sizes for the trained model's matrices
    t_f32 = t_i8 = 0
    for matrix in trained.weight_matrices().values():
        q = quantize_matrix(matrix)
        t_f32 += q.nbytes_float32
        t_i8 += q.nbytes_int8
    prompt_ids = train_tok.encode("the shelf ")
    sample_ids = trained.generate(prompt_ids, 16, greedy, use_cache=True)
    sample_text = b"".join(
        train_tok.token_bytes(i) for i in sample_ids).decode(
            "utf-8", errors="replace")

    def _metrics(m):
        return {"loss": round(m["loss"], 6),
                "perplexity": round(m["perplexity"], 6),
                "accuracy": round(m["accuracy"], 6),
                "target_tokens": m["target_tokens"]}

    after_held = report["after"]["held_out"]
    training = {
        "method": "full backprop (all parameters), Adam, grad clip 5.0, "
                  "seeded minibatch shuffle; split before tokenizer "
                  "training so held-out lines affect neither merges "
                  "nor weights",
        "config": report["config"],
        "train_lines": report["train_lines"],
        "held_out_lines": report["held_out_lines"],
        "vocab_size": report["vocab_size"],
        "parameters": report["parameters"],
        "train_seconds": round(training_s, 3),
        "epoch1_train_loss": round(report["history"][0]["train_loss"], 6),
        "final_epoch_train_loss": round(
            report["history"][-1]["train_loss"], 6),
        "before": {"train": _metrics(report["before"]["train"]),
                   "held_out": _metrics(report["before"]["held_out"])},
        "after": {"train": _metrics(report["after"]["train"]),
                  "held_out": _metrics(after_held)},
        "quantized_trained": {
            "held_out": _metrics(quant_held),
            "perplexity_delta": round(
                quant_held["perplexity"] - after_held["perplexity"], 6),
            "perplexity_delta_pct": round(
                100.0 * (quant_held["perplexity"] - after_held["perplexity"])
                / after_held["perplexity"], 4),
            "theoretical_float32_bytes": t_f32,
            "theoretical_int8_bytes": t_i8,
            "note": "all weight matrices int8 per-row scales, "
                    "dequantized; bias1 stays float",
        },
        "checkpoint": checkpoint,
        "greedy_sample": {"prompt": "the shelf ",
                          "generated_text": sample_text},
    }

    payload = {
        "corpus": "synthetic bundled text (eval/corpus.txt)",
        "model": "mechanics sections: seeded random untrained weights; "
                 "training section: gradient-descent trained model "
                 "(see 'training')",
        "config": cfg,
        "parameters": model.parameter_count(),
        "tokenizer": {
            "merges": len(tok.merges), "vocab_size": tok.vocab_size,
            "train_seconds": round(train_s, 4),
            "corpus_bytes": len(corpus.encode("utf-8")),
            "corpus_tokens": len(corpus_ids),
            "bytes_per_token": round(len(corpus.encode("utf-8")) / len(corpus_ids), 4),
            "held_out_roundtrip_exact": roundtrip_ok,
            "held_out_samples": len(held_out),
        },
        "quantization": quant,
        "memory": memory,
        "generation_throughput_cached": throughput,
        "kv_cache_speedup": cache,
        "scheduler": scheduler,
        "training": training,
    }
    out = os.path.join(HERE, "results.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    t = payload["tokenizer"]
    print(f"tokenizer: vocab={t['vocab_size']} merges={t['merges']} "
          f"bytes/token={t['bytes_per_token']} roundtrip_exact={t['held_out_roundtrip_exact']}")
    print(f"quantization: max_abs={quant['max_abs_error']} mean_abs={quant['mean_abs_error']} "
          f"cosine={quant['cosine_similarity']}")
    print(f"memory: float32={bytes_f32}B int8={bytes_i8}B ratio={memory['ratio_int8_over_float32']}")
    print(f"throughput(cached): {throughput['tokens_per_second']} tok/s over {throughput['tokens']} tokens")
    print(f"kv-cache speedup: {cache['speedup']}x over {n} tokens (outputs identical)")
    print(f"scheduler: {scheduler['requests']} requests, {scheduler['total_generated_tokens']} tokens, "
          f"{scheduler['tokens_per_second']} tok/s, mean_wait_ticks={scheduler['mean_wait_ticks']}")
    tr = training
    print(f"training: {tr['train_lines']} train / {tr['held_out_lines']} "
          f"held-out lines, vocab={tr['vocab_size']}, "
          f"params={tr['parameters']}, {tr['config']['epochs']} epochs "
          f"in {tr['train_seconds']}s")
    print(f"held-out perplexity: before={tr['before']['held_out']['perplexity']} "
          f"after={tr['after']['held_out']['perplexity']} "
          f"(train after={tr['after']['train']['perplexity']}, "
          f"held-out accuracy {tr['before']['held_out']['accuracy']} -> "
          f"{tr['after']['held_out']['accuracy']})")
    print(f"quantized trained held-out perplexity: "
          f"{tr['quantized_trained']['held_out']['perplexity']} "
          f"(delta {tr['quantized_trained']['perplexity_delta']}, "
          f"{tr['quantized_trained']['perplexity_delta_pct']}%)")
    print(f"checkpoint: float JSON {checkpoint['float_json_bytes']}B "
          f"(reload exact={checkpoint['float_reload_exact']}), "
          f"quantized JSON {checkpoint['quantized_json_bytes']}B")
    print(f"greedy sample: 'the shelf ' -> {sample_text!r}")
    print(f"\nwrote {out}")
    return payload


if __name__ == "__main__":
    run()
