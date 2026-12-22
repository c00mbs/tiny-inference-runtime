"""CLI demo: generate with the untrained seeded model, or with a
trained checkpoint (--checkpoint, see tiny_inference.train).

Without a checkpoint the weights are seeded random values and the
generated text is meaningless by design; with one, the model is
whatever was trained into that checkpoint (on the bundled synthetic
corpus, if produced by the training CLI / eval).
"""
import argparse
import json
import os
import sys
from .checkpoint import load_checkpoint
from .config import load_config
from .model import TinyTransformer
from .sampling import make_sampler
from .tokenizer import BPETokenizer

_HERE = os.path.dirname(__file__)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="tiny_inference")
    ap.add_argument("--prompt", default="the shelf ")
    ap.add_argument("--max-new-tokens", type=int, default=24)
    ap.add_argument("--config", default=None)
    ap.add_argument("--checkpoint", default=None,
                    help="trained checkpoint JSON (see tiny_inference.train); "
                         "overrides the untrained seeded model")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    if args.checkpoint:
        model, tok, _metadata = load_checkpoint(args.checkpoint)
        if tok is None:
            ap.error("checkpoint has no tokenizer")
        note = ("trained checkpoint loaded; trained on synthetic "
                "templated text, output is not general language")
    else:
        with open(os.path.join(_HERE, "corpus.txt"), encoding="utf-8") as fh:
            corpus = fh.read()
        tok = BPETokenizer.train(corpus, num_merges=cfg["num_merges"])
        model = TinyTransformer(vocab_size=cfg["vocab_size"],
                                d_model=cfg["d_model"], hidden=cfg["hidden"],
                                max_len=cfg["max_len"], seed=cfg["seed"])
        note = "untrained seeded-random weights; output is not meaningful text"
    sampler = make_sampler(cfg["sampling"], k=cfg["top_k"],
                           temperature=cfg["temperature"], seed=cfg["seed"])
    prompt_ids = tok.encode(args.prompt)
    generated = model.generate(prompt_ids, args.max_new_tokens, sampler)
    print(json.dumps({
        "note": note,
        "prompt": args.prompt, "prompt_token_ids": prompt_ids,
        "generated_token_ids": generated,
        # generated ids may split a UTF-8 sequence; decode leniently here
        "generated_text_repr": repr(
            b"".join(tok.token_bytes(i) for i in generated)
            .decode("utf-8", errors="replace")),
        "vocab_size": tok.vocab_size,
        "parameters": model.parameter_count(),
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
