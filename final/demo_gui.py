"""Browser demo: type or play a bilingual sentence and watch both models predict the next switch, word by word.

    python demo_gui.py                       # Model A and B from runs/model_a and runs/model_b, http://127.0.0.1:7860
    python demo_gui.py --run "Model B=runs/model_b" --port 8000

Each run directory needs model.pt, config.json and summary.json (written by update2/train.py). Both models are loaded
once and warmed up, so the first word answers as fast as the others. After word t a model sees words 1..t only: every
prediction runs on its own prefix (update1/dataset.py iter_prefixes), exactly as in the streaming check.

Text is split into words and tagged exactly as the training data (update1/lid.py tokenize_and_tag_spaced): Mandarin,
Cantonese and Japanese need no spaces, a segmenter cuts them and English inside them. The language pair, which sets the
decision threshold and the segmenter, is detected from the text unless one is chosen in the page.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import threading
import time
import unicodedata
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
import transformers

import setup_path  # noqa: F401
import lid
from dataset import get_tokenizer, iter_prefixes
from engine import get_device
from model import load_model

FINAL_DIR = Path(__file__).resolve().parent
BINS = ["1 to 2 words", "3 to 6 words", "7+ words"]
CACHE_SIZE = 5_000  # cached prefixes per model (keys of up to 256 subword ids: about 10 MB)
MAX_WORDS = 80  # words shown per request; the page says so when a text is longer
PAIR_NAMES = {
    "Spanish_eng": "Spanish-English", "Hindi_eng": "Hindi-English", "Malay_eng": "Malay-English",
    "Philippines_eng": "Filipino-English", "French_eng": "French-English", "German_Eng": "German-English",
    "German_French": "German-French", "Italian_eng": "Italian-English", "Russian_eng": "Russian-English",
    "Arabic_eng": "Arabic-English", "Vietnamese_eng": "Vietnamese-English", "Korean_eng": "Korean-English",
    "Japanese_eng": "Japanese-English", "Chinese_eng": "Mandarin-English", "Can_Eng": "Cantonese-English",
}
# written for the demo, not taken from the dataset
EXAMPLES = [
    ("Spanish_eng", "Cuando termine mi maestría, I will invest in sustainable projects."),
    ("Spanish_eng", "Mañana tengo una reunión con mi jefe, so I need to prepare the slides tonight."),
    ("French_eng", "Je suis allé au marché ce matin, and I bought some fresh bread for lunch."),
    ("German_Eng", "Ich habe heute leider keine Zeit, but we can meet tomorrow evening."),
    ("Hindi_eng", "Kal office mein boss ne bola that we need to finish the report by Friday."),
    ("Malay_eng", "Saya rasa we should go early sebab traffic jam teruk sangat petang ni."),
    ("Philippines_eng", "Grabe yung traffic kanina, I was late for my meeting pero okay lang naman."),
    ("Chinese_eng", "我觉得这个project的deadline太紧了，we need more time。"),
    ("Can_Eng", "我哋聽日有個meeting，記得準時到，don't be late。"),
    ("Japanese_eng", "明日のmeetingはキャンセルになりました、but we can talk online。"),
]
LANG_NAMES = {"en": "English", **{l1: name for l1, name, _, _ in lid.PAIRS.values()}, "fr": "French"}
# While the text is still all English there is no pair to detect: the words are split like a Latin-script pair and
# every model uses the median of its own per-pair thresholds.
FALLBACK_PAIR = "Spanish_eng"

# ---------------------------------------------------------------- language pair detection
# Written Cantonese only. Characters that Traditional-script Mandarin also uses (係 in 關係, 咁, 乜) are left out.
CANTONESE_CHARS = set("嘅唔咗佢冇啲嘢喺嚟哋噉睇畀咩嗰冚嘞")
# Letters only Vietnamese uses: ă đ ơ ư and the tone-marked vowels of Latin Extended Additional (U+1EA0 to U+1EF9).
# â ê ô are left out because French writes them too (être, même, côté).
VIETNAMESE = re.compile(r"[ăđĩũơưĂĐĨŨƠƯẠ-ỹ]")
COMMON_ZIPF = 3.0  # a word at least this frequent in a language counts as a word of that language
ENGLISH_COMMON_ZIPF = 4.5  # the, to, is, me, so, do are above it; ki, ke, ko, ne, mein below
# A Hinglish word counts as shared with another language only above this: di, der, kam, bola (4.0 and more) are real
# words there, while kal, hoon, raha, nahi (3.0 to 4.0) are Hindi that leaked into the Malay or Filipino word lists.
HINDI_SHARED_ZIPF = 4.0
SCRIPT_PAIRS = [("Arabic_eng", "ar"), ("Korean_eng", "ko"), ("Russian_eng", "ru"), ("Hindi_eng", "hi")]
FREQ_LANGS = {"es": "Spanish_eng", "fr": "French_eng", "de": "German_Eng", "it": "Italian_eng",
              "ms": "Malay_eng", "fil": "Philippines_eng", "vi": "Vietnamese_eng"}


def detect_pair(text: str) -> tuple[str | None, str]:
    """Guess the language pair from the text: (pair or None, how it was decided)."""
    letters = [ch for ch in text if unicodedata.category(ch).startswith("L")]
    if any(lid._in_ranges(ord(ch), [(0x3040, 0x30FF), (0xFF66, 0xFF9F)]) for ch in letters):
        return "Japanese_eng", "kana"
    if any(lid._in_ranges(ord(ch), lid.CJK_RANGES) for ch in letters):
        return ("Can_Eng", "Cantonese characters") if CANTONESE_CHARS & set(text) else ("Chinese_eng", "Han characters")
    for pair, code in SCRIPT_PAIRS:
        if any(lid._in_ranges(ord(ch), lid.SCRIPT_RANGES[code]) for ch in letters):
            return pair, "script"
    if VIETNAMESE.search(text):
        return "Vietnamese_eng", "Vietnamese letters"
    votes = {code: 0.0 for code in [*FREQ_LANGS, "hi"]}
    for raw in text.split():
        w = lid._strip_edges(raw).lower()
        if not w or not lid._has_latin(w):
            continue
        if w in lid.HINGLISH_AMBIGUOUS:  # ne, se, ki, ko, mein: Hindi function words that other languages share
            if lid._zipf(w, "en") < ENGLISH_COMMON_ZIPF:  # but not the, to, is, me, so: those are plain English
                votes["hi"] += 0.3
            continue
        z = {code: lid._zipf(w, code) for code in FREQ_LANGS}
        for code in z:
            if set(w) & lid.DIACRITIC_HINTS[code]:
                z[code] += 1.0
        best = max(z, key=z.get)
        weight = 1.0
        if w in lid.HINGLISH_SURE:
            # romanized Hindi; a word that is also common in a candidate language (hai, der, kam, di) is split
            shared = z[best] >= HINDI_SHARED_ZIPF
            votes["hi"] += 0.5 if shared else 1.0
            if not shared:
                continue
            weight = 0.5
        if z[best] >= lid._zipf(w, "en") + lid.FREQ_MARGIN and z[best] >= COMMON_ZIPF:
            votes[best] += weight
    best = max(votes, key=votes.get)
    if votes[best] == 0:
        return None, "only English so far"
    if best in ("de", "fr"):
        other = "fr" if best == "de" else "de"
        if votes[other] >= 2 and votes[other] >= 0.3 * votes[best]:
            return "German_French", "word frequency"
    return ("Hindi_eng" if best == "hi" else FREQ_LANGS[best]), "word frequency"


def split_words(text: str, pair: str, live: bool) -> tuple[list[str], list[str], list[bool]]:
    """Words, language tags and spaces as in the training data. While typing live, the last word is left out until it
    is finished (a space or punctuation after it), except in CJK text, where the input method commits whole words.

    The text is one turn, tokenized in one call like a turn of the dataset, and its first word gets the spacing that
    update1/split.py build_conversation gives a turn: a space in front for Latin and other spaced scripts, none for
    Mandarin, Cantonese and Japanese."""
    triples = lid.tokenize_and_tag_spaced(text.strip(), pair) if text.strip() else []
    if triples:
        w, lang, _ = triples[0]
        triples[0] = (w, lang, lid.PAIRS[pair][3] != "cjk")
    if live and triples and text and not text[-1].isspace():
        # still inside a word of a space-separated script (a digit at the end is glued to the previous CJK word or
        # dropped by the tokenizer, so it never means an unfinished word)
        last = text[-1]
        cjk = lid._in_ranges(ord(last), lid.SCRIPT_RANGES["ja"])
        if unicodedata.category(last).startswith("L") and not cjk:
            triples = triples[:-1]
    return [t[0] for t in triples], [t[1] for t in triples], [t[2] for t in triples]


def make_conv(words: list[str], langs: list[str], space: list[bool], pair: str) -> dict:
    return {"pair": pair, "conv_id": f"{pair}_demo", "words": words, "langs": langs, "space_before": space,
            "y_sw": [0] * len(words), "y_dur": [-1] * len(words)}


class Runner:
    def __init__(self, label: str, run_dir: Path, device: torch.device):
        self.label = label
        config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        self.thresholds = summary.get("thresholds", {})
        self.fallback_threshold = statistics.median(self.thresholds.values()) if self.thresholds else 0.5
        self.test_f1 = summary.get("test", {}).get("mean_F1")
        self.max_len, self.stride = config.get("max_len", 256), config.get("stride", 128)
        self.tok = get_tokenizer(config["model"])
        self.model = load_model(run_dir / "model.pt", config["model"]).to(device).float().eval()
        self.describe = self.model.describe()
        self.device = device
        # The prediction after a word depends only on the subword ids of its prefix, so it is computed once: live
        # typing then runs only the new words instead of every prefix again on every keystroke.
        self.cache: OrderedDict[tuple[int, ...], tuple[float, list[float]]] = OrderedDict()

    @torch.no_grad()
    def _head(self, prefix: list[int]) -> tuple[float, list[float]]:
        key = tuple(prefix)
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        ids = torch.tensor([prefix], device=self.device)
        sw, dur = self.model(ids, torch.ones_like(ids))
        out = (float(torch.softmax(sw[0, -1].float(), -1)[1]), torch.softmax(dur[0, -1].float(), -1).tolist())
        self.cache[key] = out
        if len(self.cache) > CACHE_SIZE:
            self.cache.popitem(last=False)
        return out

    def threshold(self, pair: str | None) -> float:
        return self.thresholds.get(pair, self.fallback_threshold) if pair else self.fallback_threshold

    def predict(self, conv: dict, detected: bool = True) -> dict:
        rows = []
        for w, prefix, _, _ in iter_prefixes(conv, self.tok, max_len=self.max_len, stride=self.stride):
            p, d = self._head(prefix)
            rows.append({"w": conv["words"][w], "lang": conv["langs"][w], "space": conv["space_before"][w],
                         "p": round(p, 4), "dur": [round(x, 4) for x in d], "bin": int(max(range(3), key=d.__getitem__))})
        return {"label": self.label, "threshold": self.threshold(conv["pair"] if detected else None), "words": rows}


RUNNERS: list[Runner] = []
LOCK = threading.Lock()
INFO: dict = {}


class DemoServer(ThreadingHTTPServer):
    # On Windows SO_REUSEADDR lets a second server bind a port that is already listening, and the browser then talks
    # to either one. Without it a second demo on the same port fails to start, as it should.
    allow_reuse_address = sys.platform != "win32"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # keep the terminal quiet during the talk
        pass

    def send(self, code: int, body: bytes, ctype: str) -> None:
        try:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass  # the page was reloaded or closed while the request ran: nobody is waiting for the answer

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self.send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
        elif self.path == "/info":
            self.send(200, json.dumps(INFO).encode("utf-8"), "application/json")
        else:
            self.send(404, b"not found", "text/plain")

    def do_POST(self):
        if self.path != "/predict":
            return self.send(404, b"not found", "text/plain")
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            text = str(req.get("text", ""))[:2000]
            t0 = time.perf_counter()
            pair_req = req.get("pair")
            # one request at a time: the GPU, and the segmenters in lid (one shared MeCab tagger for Japanese,
            # jieba, pycantonese) are not safe to call from two threads at once
            with LOCK:
                if isinstance(pair_req, str) and pair_req in PAIR_NAMES:
                    pair, how, auto, known = pair_req, "chosen", False, True
                else:
                    detected, how = detect_pair(text)
                    pair, auto, known = detected or FALLBACK_PAIR, True, detected is not None
                    if not known:
                        how = "only English so far; median threshold of each model"
                words, langs, space = split_words(text, pair, bool(req.get("live")))
                total = len(words)
                words, langs, space = words[:MAX_WORDS], langs[:MAX_WORDS], space[:MAX_WORDS]
                conv = make_conv(words, langs, space, pair)
                out = [r.predict(conv, known) for r in RUNNERS] if words else [
                    {"label": r.label, "threshold": r.threshold(pair if known else None), "words": []} for r in RUNNERS]
            ms = (time.perf_counter() - t0) * 1000
            l1, _, l2, _ = lid.PAIRS[pair]
            body = {"models": out, "ms": round(ms, 1), "n": len(words), "total": total, "pair": pair,
                    "pair_name": PAIR_NAMES[pair], "auto": auto, "how": how,
                    "langs": {l1: LANG_NAMES[l1], l2: LANG_NAMES[l2]}, "l1": l1}
            self.send(200, json.dumps(body, ensure_ascii=False).encode("utf-8"), "application/json")
        except Exception as e:  # show the error in the page instead of a dropped connection
            self.send(500, json.dumps({"error": str(e)}).encode("utf-8"), "application/json")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", default=None, help='"<label>=<run dir>"; default: Model A and Model B in runs/')
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)
    runs = args.run or ["Model A (XLM-R + causal mask)=runs/model_a", "Model B (Qwen2.5-0.5B)=runs/model_b"]

    # take the port before spending ~20 s on the models, so a second demo fails at once
    try:
        server = DemoServer((args.host, args.port), Handler)
    except OSError as e:
        raise SystemExit(f"port {args.port} is already in use ({e}). Stop the other demo (Ctrl+C in its terminal) "
                         f"or start this one with --port {args.port + 1}.")
    transformers.logging.set_verbosity_error()
    device = get_device(args.device)
    for spec in runs:
        label, _, path = spec.partition("=")
        run_dir = Path(path) if Path(path).is_absolute() else FINAL_DIR / path
        if not (run_dir / "model.pt").exists():
            print(f"skip {label}: no model.pt in {run_dir}")
            continue
        print(f"loading {label} from {run_dir} ...", flush=True)
        RUNNERS.append(Runner(label, run_dir, device))
    if not RUNNERS:
        raise SystemExit("no model found; put model.pt, config.json and summary.json in final/runs/model_a and model_b")
    t0 = time.perf_counter()
    for pair, text in EXAMPLES:  # warm-up: the first GPU pass is slow; also loads the segmenters and word lists
        conv = make_conv(*split_words(text, pair, False), pair)
        for r in RUNNERS:
            r.predict(conv)
        if detect_pair(text)[0] != pair:
            print(f"note: example detected as {detect_pair(text)[0]}, not {pair}: {text}")
    print(f"warm-up {time.perf_counter() - t0:.1f} s", flush=True)
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else str(device)
    INFO.update({
        "device": gpu,
        "models": [{"label": r.label, "describe": r.describe, "test_f1": r.test_f1} for r in RUNNERS],
        "pairs": [{"key": k, "name": v} for k, v in sorted(PAIR_NAMES.items(), key=lambda kv: kv[1])],
        "examples": [{"pair": p, "text": t} for p, t in EXAMPLES],
        "bins": BINS,
    })
    print(f"demo ready on {gpu}: http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Streaming Switch Demo</title>
<style>
  :root {
    --bg: #f6f7f9; --panel: #ffffff; --ink: #1e2433; --muted: #5b6475; --line: #dde1e8;
    --teal: #0f7b72; --teal-soft: #e3f1ef; --orange: #e3892b; --orange-soft: #fcefe0; --grey: #c9ced8;
    --l1: #d9efec; --l2: #e4e3f6;
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--ink);
         font: 16px/1.45 "Segoe UI", system-ui, -apple-system, sans-serif; }
  header { background: var(--ink); color: #fff; padding: 18px 32px; display: flex; align-items: baseline;
           gap: 20px; flex-wrap: wrap; }
  header h1 { margin: 0; font-size: 22px; font-weight: 600; }
  header .sub { color: #b8bfcc; font-size: 14px; }
  header .dev { margin-left: auto; font-size: 13px; color: #b8bfcc; }
  header .dev b { color: #7fd6cc; font-weight: 600; }
  main { max-width: 1280px; margin: 0 auto; padding: 16px 32px 32px; }
  .controls { background: var(--panel); border: 1px solid var(--line); border-radius: 10px; padding: 18px 20px;
              display: grid; gap: 14px; }
  .row { display: flex; gap: 12px; align-items: center; flex-wrap: wrap; }
  label.small { font-size: 13px; color: var(--muted); }
  select, input[type=text] { font: inherit; border: 1px solid var(--line); border-radius: 8px; padding: 8px 10px;
                             background: #fff; color: var(--ink); }
  input[type=text] { flex: 1; min-width: 260px; font-size: 20px; padding: 12px 14px; }
  input[type=text]:focus, select:focus { outline: 2px solid var(--teal); outline-offset: 1px; }
  button { font: inherit; font-weight: 600; border-radius: 8px; padding: 10px 18px; cursor: pointer;
           border: 1px solid var(--teal); background: var(--teal); color: #fff; }
  button.ghost { background: #fff; color: var(--teal); }
  button:disabled { opacity: .5; cursor: default; }
  .mode { display: inline-flex; border: 1px solid var(--line); border-radius: 8px; overflow: hidden; }
  .mode button { border: 0; border-radius: 0; background: #fff; color: var(--muted); padding: 8px 14px; }
  .mode button.on { background: var(--ink); color: #fff; }
  .hint { font-size: 13px; color: var(--muted); }
  .lanes { display: grid; gap: 14px; margin-top: 16px; }
  .lane { background: var(--panel); border: 1px solid var(--line); border-radius: 10px; padding: 12px 20px 14px; }
  .lane-head { display: flex; align-items: baseline; gap: 12px; flex-wrap: wrap; margin-bottom: 6px; }
  .lane-head h2 { margin: 0; font-size: 18px; }
  .lane-head .meta { font-size: 13px; color: var(--muted); }
  .lane-body { display: grid; grid-template-columns: minmax(0, 1fr) 300px; gap: 22px; align-items: center; }
  .words { display: flex; flex-wrap: wrap; align-items: flex-end; gap: 6px 4px; min-height: 96px; align-content: center; }
  .w { display: flex; flex-direction: column; align-items: center; gap: 4px; }
  .w.new { animation: pop .18s ease-out; }
  @keyframes pop { from { opacity: 0; transform: translateY(6px); } to { opacity: 1; transform: none; } }
  .w.end .bar { background: transparent; }
  .w.end .chip { background: #eef0f4; color: var(--muted); cursor: default; }
  .bar { width: 100%; min-width: 34px; height: 44px; background: #eef0f4; border-radius: 4px; position: relative;
         overflow: hidden; }
  .bar .fill { position: absolute; left: 0; right: 0; bottom: 0; background: var(--grey); }
  .bar .thr { position: absolute; left: 0; right: 0; border-top: 2px dashed var(--ink); opacity: .55; }
  .w.hit .bar .fill { background: var(--orange); }
  .pv { font: 600 13px/1 ui-monospace, "Cascadia Mono", Consolas, monospace; color: var(--muted); }
  .w.hit .pv { color: var(--orange); }
  .chip { padding: 6px 10px; border-radius: 7px; background: var(--l1); color: var(--ink);
          font-size: 18px; white-space: nowrap; border: 2px solid transparent; cursor: pointer; }
  .chip.l2 { background: var(--l2); }
  .w.cur .chip { border-color: var(--ink); }
  .legend { display: inline-flex; gap: 14px; font-size: 13px; color: var(--muted); align-items: center; }
  .legend i { display: inline-block; width: 14px; height: 14px; border-radius: 3px; vertical-align: -2px; margin-right: 5px; }
  .detected { font-size: 13px; color: var(--muted); }
  .detected b { color: var(--ink); }
  .sep { align-self: stretch; display: flex; flex-direction: column; align-items: center; justify-content: flex-end;
         gap: 4px; margin: 0 4px; }
  .sep .line { flex: 1; border-left: 3px dashed var(--orange); }
  .sep .tag { font-size: 12px; font-weight: 700; color: var(--orange); white-space: pre; text-align: center;
              line-height: 1.25; }
  .detail { border-left: 1px solid var(--line); padding-left: 20px; }
  .detail .after { font-size: 13px; color: var(--muted); }
  .detail .after b { color: var(--ink); }
  .bigp { font: 700 38px/1.1 ui-monospace, "Cascadia Mono", Consolas, monospace; margin: 2px 0 0; }
  .bigp.hit { color: var(--orange); }
  .gauge { height: 10px; background: #eef0f4; border-radius: 5px; position: relative; margin: 6px 0 4px; }
  .gauge .fill { position: absolute; left: 0; top: 0; bottom: 0; border-radius: 5px; background: var(--grey); }
  .gauge .fill.hit { background: var(--orange); }
  .gauge .thr { position: absolute; top: -4px; bottom: -4px; border-left: 2px solid var(--ink); }
  .verdict { font-weight: 600; margin: 4px 0 4px; }
  .verdict.hit { color: var(--orange); }
  .dur { display: grid; grid-template-columns: 92px 1fr 44px; gap: 6px 8px; align-items: center; font-size: 13px; }
  .dur .track { height: 12px; background: #eef0f4; border-radius: 3px; overflow: hidden; }
  .dur .track div { height: 100%; background: var(--teal); }
  .dur .best .track div { background: var(--ink); }
  .dur.off { opacity: .45; }
  .dur-title { font-size: 13px; color: var(--muted); margin: 2px 0 4px; }
  .empty { color: var(--muted); font-size: 14px; align-self: center; }
  footer { margin-top: 18px; font-size: 13px; color: var(--muted); }
  .err { color: #b3261e; font-weight: 600; }
  @media (max-width: 860px) {
    main, header { padding-left: 16px; padding-right: 16px; }
    .lane-body { grid-template-columns: 1fr; }
    .detail { border-left: 0; padding-left: 0; border-top: 1px solid var(--line); padding-top: 12px; }
  }
</style>
</head>
<body>
<header>
  <h1>Will the next word switch language?</h1>
  <span class="sub">Streaming code-switch prediction · Team 9 · CS6140</span>
  <span class="dev" id="dev">loading…</span>
</header>
<main>
  <section class="controls">
    <div class="row">
      <div class="mode" role="tablist">
        <button id="m-play" class="on">Play a sentence</button>
        <button id="m-live">Type live</button>
      </div>
      <label class="small" for="pair">Language pair</label>
      <select id="pair"><option value="auto">Auto-detect</option></select>
      <span class="detected" id="detected"></span>
      <label class="small" for="ex">Example</label>
      <select id="ex"><option value="">choose…</option></select>
    </div>
    <div class="row">
      <input type="text" id="text" autocomplete="off" spellcheck="false" placeholder="Type a bilingual sentence…">
      <button id="play">Play ▶</button>
      <button id="stop" class="ghost" disabled>Stop</button>
    </div>
    <div class="row">
      <label class="small" for="speed">Speed</label>
      <input type="range" id="speed" min="150" max="1500" step="50" value="700">
      <span class="hint" id="speedv">0.70 s per word</span>
      <span class="hint" id="modehint">Words appear one at a time; each model sees only the words so far.</span>
      <span class="legend" id="legend"></span>
    </div>
  </section>
  <section class="lanes" id="lanes"></section>
  <footer id="foot"><b>Bar</b>: probability that the next word is in the other language; the black dashed line in it is
    the pair's threshold, tuned on dev. <b>Orange line</b>: the bar passed the threshold, so the model expects the language
    to switch right after this word; the label gives how many words the new language will last (duration head).
    <b>Word colours</b>: the language each word is actually in, so a colour change is a real switch.</footer>
</main>
<script>
const $ = (id) => document.getElementById(id);
let INFO = null, mode = "play", timer = null, result = null, shown = 0, cur = -1, liveSeq = 0, debounce = null;
let animFrom = 0;  // words before this index were already on screen: no fade-in on re-render

const isEnd = (m, i) => mode === "play" && i === m.words.length - 1;
const SHORT_BINS = ["1–2 words", "3–6 words", "7+ words"];

function el(tag, cls, text) { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; }

async function init() {
  INFO = await (await fetch("/info")).json();
  $("dev").innerHTML = "";
  $("dev").append("running on ", el("b", null, INFO.device));
  for (const p of INFO.pairs) { const o = el("option", null, p.name); o.value = p.key; $("pair").append(o); }
  INFO.examples.forEach((x, i) => { const o = el("option", null, x.text.length > 60 ? x.text.slice(0, 57) + "…" : x.text); o.value = i; $("ex").append(o); });
  $("pair").value = "auto";
  $("text").value = INFO.examples[0].text;
  renderEmpty();
}

function renderEmpty() {
  const lanes = $("lanes"); lanes.innerHTML = "";
  for (const m of INFO.models) {
    const lane = el("div", "lane");
    const head = el("div", "lane-head");
    head.append(el("h2", null, m.label), el("span", "meta", "test F1 " + (m.test_f1 != null ? m.test_f1.toFixed(3) : "n/a")));
    const body = el("div", "lane-body");
    body.append(el("div", "words"), el("div", "detail"));
    body.firstChild.append(el("span", "empty", "Press Play or start typing."));
    lane.append(head, body); lanes.append(lane);
  }
}

async function predict(text, live) {
  const r = await fetch("/predict", { method: "POST", headers: { "Content-Type": "application/json" },
                                      body: JSON.stringify({ text, live: !!live, pair: $("pair").value }) });
  const j = await r.json();
  if (j.error) throw new Error(j.error);
  return j;  // the caller shows the pair once it knows the answer is not stale
}

const truncNote = (j) => j.total > j.n ? " Only the first " + j.n + " of " + j.total + " words are shown." : "";

function showPair(j) {
  const d = $("detected"); d.innerHTML = "";
  if (j.auto && j.how.startsWith("only English")) d.append("→ " + j.how);
  else if (j.auto) d.append("→ ", el("b", null, j.pair_name), " (" + j.how + ")");
  const lg = $("legend"); lg.innerHTML = "";
  for (const [code, name] of Object.entries(j.langs)) {
    const s = el("span"), i = el("i"); i.style.background = code === j.l1 ? "var(--l1)" : "var(--l2)";
    s.append(i, name); lg.append(s);
  }
}

function render() {
  const lanes = $("lanes").children;
  result.models.forEach((m, k) => {
    const words = lanes[k].querySelector(".words"), detail = lanes[k].querySelector(".detail");
    const f1 = INFO.models[k].test_f1;
    lanes[k].querySelector(".meta").textContent = (f1 != null ? "test F1 " + f1.toFixed(3) + " · " : "") +
      "threshold " + m.threshold.toFixed(2) + " for " + (result.pair_name || "");
    words.innerHTML = "";
    if (!shown) words.append(el("span", "empty", mode === "live" ? "Start typing; a word counts once it is finished." : "Press Play."));
    for (let i = 0; i < shown; i++) {
      const r = m.words[i];
      if (isEnd(m, i)) {  // nothing follows the last word of a played sentence: no prediction to show
        const w = el("div", "w end" + (i >= animFrom ? " new" : ""));
        w.append(el("div", "bar"), el("span", "pv", "end"), el("span", "chip" + (r.lang === result.l1 ? "" : " l2"), r.w));
        words.append(w);
        continue;
      }
      const hit = r.p >= m.threshold;
      const w = el("div", "w" + (hit ? " hit" : "") + (i === cur ? " cur" : "") + (i >= animFrom ? " new" : ""));
      const bar = el("div", "bar"), fill = el("div", "fill"), thr = el("div", "thr");
      fill.style.height = (r.p * 100).toFixed(1) + "%"; thr.style.bottom = (m.threshold * 100) + "%";
      bar.append(fill, thr);
      const chip = el("span", "chip" + (r.lang === result.l1 ? "" : " l2"), r.w);
      chip.title = "click to inspect";
      chip.onclick = () => { cur = i; render(); };
      w.append(bar, el("span", "pv", r.p.toFixed(2)), chip);
      words.append(w);
      if (hit) {
        const sep = el("div", "sep");
        sep.append(el("span", "tag", "switch →\n" + SHORT_BINS[r.bin]), el("div", "line"));
        words.append(sep);
      }
    }
    detail.innerHTML = "";
    let i = cur >= 0 ? cur : shown - 1;
    if (i >= 0 && isEnd(m, i)) i -= 1;
    if (i < 0 || !m.words[i]) { detail.append(el("span", "empty", "")); return; }
    const r = m.words[i], hit = r.p >= m.threshold;
    const after = el("div", "after"); after.append("after word " + (i + 1) + ": ", el("b", null, "“" + r.w + "”"));
    const big = el("div", "bigp" + (hit ? " hit" : ""), r.p.toFixed(2));
    const g = el("div", "gauge"), gf = el("div", "fill" + (hit ? " hit" : "")), gt = el("div", "thr");
    gf.style.width = (r.p * 100) + "%"; gt.style.left = (m.threshold * 100) + "%"; g.append(gf, gt);
    const verdict = el("div", "verdict" + (hit ? " hit" : ""),
      hit ? "Switch expected; new language lasts " + INFO.bins[r.bin] : "Next word: same language");
    const dt = el("div", "dur-title", hit ? "Duration head: how long the new language lasts" : "Duration head (only used after a predicted switch)");
    const dur = el("div", "dur" + (hit ? "" : " off"));
    r.dur.forEach((p, b) => {
      const name = el("span", b === r.bin ? "best" : null, INFO.bins[b]);
      const track = el("div", "track" + ""), f = el("div"); f.style.width = (p * 100) + "%"; track.append(f);
      const wrap = el("div", b === r.bin ? "best" : null); wrap.style.display = "contents";
      wrap.append(name, track, el("span", "pv", p.toFixed(2)));
      dur.append(wrap);
    });
    detail.append(after, big, el("div", "hint", "P(switch), threshold " + m.threshold.toFixed(2)), g, verdict, dt, dur);
  });
  animFrom = shown;
}

function stop() { clearTimeout(timer); timer = null; $("stop").disabled = true; $("play").disabled = false; }

async function play() {
  stop();
  const text = $("text").value.trim();
  if (!text) return;
  $("play").disabled = true;
  try { result = await predict(text); }
  catch (e) {  // shown next to the controls, like live mode; the explanation in the footer stays
    $("modehint").innerHTML = ""; $("modehint").append(el("span", "err", "Error: " + e.message + " (is the server still loading?)"));
    $("play").disabled = false; return;
  }
  showPair(result);
  shown = 0; cur = -1; render();
  const n = result.models[0].words.length;
  if (!n) {  // only digits, emoji or punctuation: nothing the models can read
    $("modehint").textContent = "No words to play: type a sentence with letters.";
    stop(); return;
  }
  $("modehint").textContent = "Words appear one at a time; each model sees only the words so far." + truncNote(result);
  $("stop").disabled = false;
  const step = () => {
    shown++; render();
    if (shown < n) timer = setTimeout(step, +$("speed").value); else stop();
  };
  timer = setTimeout(step, 250);
}

function liveUpdate() {
  clearTimeout(debounce);
  debounce = setTimeout(async () => {
    const raw = $("text").value;
    const seq = ++liveSeq;
    try {
      const r = await predict(raw, true);
      if (seq !== liveSeq) return;  // an older request answered late: keep what the newer one showed
      result = r; shown = r.models[0].words.length; cur = -1; showPair(r); render();
      $("modehint").textContent = "Live: " + r.n + " words, all predictions in " + r.ms.toFixed(0) + " ms on " + INFO.device + "." + truncNote(r);
    } catch (e) { $("modehint").textContent = "Error: " + e.message; }
  }, 120);
}

function setMode(m) {
  mode = m; stop();
  clearTimeout(debounce); liveSeq++;  // a live update still on its way must not land in the other mode
  $("m-play").classList.toggle("on", m === "play"); $("m-live").classList.toggle("on", m === "live");
  $("play").style.display = $("stop").style.display = m === "play" ? "" : "none";
  $("modehint").textContent = m === "play" ? "Words appear one at a time; each model sees only the words so far."
                                           : "Type in any pair; after every finished word both models predict the next one.";
  if (m === "live") { $("text").value = ""; $("text").focus(); shown = 0; renderEmpty(); liveUpdate(); }
  else renderEmpty();
}

$("m-play").onclick = () => setMode("play");
$("m-live").onclick = () => setMode("live");
$("play").onclick = play;
$("stop").onclick = stop;
$("text").addEventListener("input", () => { if (mode === "live") liveUpdate(); });
$("text").addEventListener("keydown", (e) => { if (e.key === "Enter" && mode === "play") play(); });
$("pair").onchange = () => { if (mode === "live") liveUpdate(); else if (result) play(); };
$("ex").onchange = () => {
  if ($("ex").value === "") return;  // the "choose…" placeholder
  const x = INFO.examples[+$("ex").value]; if (!x) return;
  $("pair").value = "auto"; $("text").value = mode === "live" ? x.text + " " : x.text;
  if (mode === "live") liveUpdate(); else play();
};
$("speed").oninput = () => { $("speedv").textContent = (+$("speed").value / 1000).toFixed(2) + " s per word"; };
init();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main(sys.argv[1:])
