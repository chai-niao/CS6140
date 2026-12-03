"""Streaming demo: feed a sentence to a trained model one word at a time and show both heads after every word.

    python demo.py --run_dir <run dir with model.pt> --pair Spanish_eng \
                   --text "Cuando termine mi maestría, I will invest in sustainable projects."
    python demo.py --run_dir <run dir> --conv_id Spanish_eng_1797      # a test conversation, with its true labels
    python demo.py ... --delay 0.7                                      # pause after every word (live presentation)

After word t the model has seen words 1..t only (update1/dataset.py iter_prefixes, the same view as the streaming
check). It prints P(switch) for the next word, the decision with the pair's threshold tuned on dev, and, when a
switch is predicted, the duration head's run length for the new language. --text splits on spaces, so it suits
the space-separated pairs; for Mandarin, Cantonese and Japanese use --conv_id.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import torch
import transformers

import setup_path  # noqa: F401
from data import DEFAULT_DATA_DIR, load_convs, pair_of
from dataset import get_tokenizer, iter_prefixes
from engine import get_device
from model import load_model

BINS = ["1 to 2 words", "3 to 6 words", "7+ words"]


def find_conv(data_dir: str, conv_id: str) -> dict:
    for split in ("test", "dev", "train"):
        for c in load_convs(data_dir, split, [pair_of(conv_id)]):
            if c["conv_id"] == conv_id:
                return c
    raise SystemExit(f"conversation {conv_id} not found under {data_dir}")


def text_conv(text: str, pair: str) -> dict:
    words = text.split()
    return {"pair": pair, "conv_id": f"{pair}_demo", "words": words, "langs": ["?"] * len(words),
            "space_before": [True] * len(words), "y_sw": [0] * (len(words) - 1) + [-1], "y_dur": [-1] * len(words)}


@torch.no_grad()
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--pair", default=None, help="language pair of --text (picks the threshold), e.g. Spanish_eng")
    ap.add_argument("--text", default=None)
    ap.add_argument("--conv_id", default=None)
    ap.add_argument("--data_dir", default=str(DEFAULT_DATA_DIR))
    ap.add_argument("--max_words", type=int, default=40)
    ap.add_argument("--delay", type=float, default=0.0, help="seconds to wait after every word")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)
    if bool(args.text) == bool(args.conv_id):
        ap.error("give either --text (with --pair) or --conv_id")

    transformers.logging.set_verbosity_error()  # loading XLM-R as a decoder reports unused pooler weights
    run = Path(args.run_dir)
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    thresholds = json.loads((run / "summary.json").read_text(encoding="utf-8")).get("thresholds", {})
    device = get_device(args.device)
    tok = get_tokenizer(config["model"])
    model = load_model(run / "model.pt", config["model"]).to(device).float().eval()
    conv = find_conv(args.data_dir, args.conv_id) if args.conv_id else text_conv(args.text, args.pair or "Spanish_eng")
    pair = conv["pair"]
    t = thresholds.get(pair, 0.5)
    truth = args.conv_id is not None
    print(f"{model.describe()}\npair {pair}, threshold {t:.2f} (tuned on dev); the model sees only the words so far\n")
    head = f"{'t':>3}  {'word':<20} {'P(switch)':>9}  {'':<20} {'prediction':<28}"
    print(head + ("  truth" if truth else ""))
    print("-" * (len(head) + (24 if truth else 0)))
    max_len, stride = config.get("max_len", 256), config.get("stride", 128)
    # warm-up: the first GPU passes are slow (kernels, allocator); two short prefixes are enough
    for _, prefix, _, _ in itertools.islice(iter_prefixes(conv, tok, max_len=max_len, stride=stride), 2):
        ids = torch.tensor([prefix], device=device)
        model(ids, torch.ones_like(ids))
    for w, prefix, y_sw, y_dur in iter_prefixes(conv, tok, max_len=max_len, stride=stride):
        if w >= args.max_words:
            break
        ids = torch.tensor([prefix], device=device)
        sw, dur = model(ids, torch.ones_like(ids))
        p = float(torch.softmax(sw.float(), -1)[0, -1, 1])
        d = int(dur[0, -1].argmax())
        if w == len(conv["words"]) - 1:  # nothing follows the last word: no prediction to show
            print(f"{w + 1:>3}  {conv['words'][w]:<20} {'':>9}  {'':<20} {'(end of text)':<28}", flush=True)
            break
        bar = "#" * round(p * 20)
        pred = f"switch, then {BINS[d]}" if p >= t else ""
        line = f"{w + 1:>3}  {conv['words'][w]:<20} {p:>9.2f}  {bar:<20} {pred:<28}"
        if truth:
            nxt = conv["langs"][w + 1] if w + 1 < len(conv["langs"]) else ""
            line += f"  {conv['langs'][w]}" + (f" -> {nxt}, then {BINS[y_dur]}" if y_sw == 1 else "")
        print(line, flush=True)
        if args.delay:
            time.sleep(args.delay)


if __name__ == "__main__":
    main(sys.argv[1:])
