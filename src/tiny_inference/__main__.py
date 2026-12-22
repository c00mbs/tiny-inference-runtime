"""CLI demo: train BPE on the bundled corpus, generate (untrained model).

The model weights are seeded random values, so generated text is
meaningless by design; this demonstrates the runtime path end to end.
"""
import argparse
import json
import os
import sys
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
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    with open(os.path.join(_HERE, "corpus.txt"), encoding="utf-8") as fh:
        corpus = fh.read()
    tok = BPETokenizer.train(corpus, num_merges=cfg["num_merges"])
    model = TinyTransformer(vocab_size=cfg["vocab_size"], d_model=cfg["d_model"],
                            hidden=cfg["hidden"], max_len=cfg["max_len"],
                            seed=cfg["seed"])
    sampler = make_sampler(cfg["sampling"], k=cfg["top_k"],
                           temperature=cfg["temperature"], seed=cfg["seed"])
    prompt_ids = tok.encode(args.prompt)
    generated = model.generate(prompt_ids, args.max_new_tokens, sampler)
    print(json.dumps({
        "note": "untrained seeded-random weights; output is not meaningful text",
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
