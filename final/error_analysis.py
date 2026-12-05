"""Error analysis of the switch predictions on the test split (final stage, week 13).

    python error_analysis.py --pred "Model A=runs/a_seed1/test_predictions.csv.gz" \
                             --pred "Model B=runs/b_seed1/test_predictions.csv.gz" \
                             --pred "Model A, no punctuation=runs/a_nopunct/test_predictions.csv.gz" \
                             --out results/error_analysis

Input: the word-level predictions written by update2/evaluate.py --save_predictions 1 (one row per scored
word: conv_id, word_idx, p_switch, pred_sw with the pair's dev threshold, y_sw, dur_pred, y_dur), joined
with the test conversations of update1/data_processed (words, langs, cs_type).

Questions and outputs (error_analysis.md, per_pair.csv, samples_<run>.md):
  1. Short switches. Recall of true switches by the length of the coming run (1 to 2, 3 to 6, 7+ words),
     per pair, and the correlation across pairs between F1 and the share of 1 to 2 word switches.
  2. Punctuation. Switch rate, recall and precision after a word that ends in punctuation and after one that
     does not; the share of switches announced by punctuation, overall and by conversation type (the dataset's
     cs_type label of the whole conversation).
  3. Timing. How many missed switches were predicted one word early or late, and how many false alarms sit
     next to a true switch.
  4. Duration head. Confusion matrix of the run-length bin at true switches.
  5. Samples. Random missed switches and false alarms of the weakest pairs, with the language tags of the
     context, for a manual check of tagging noise.
"""
from __future__ import annotations

import argparse
import random
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

import setup_path  # noqa: F401
from data import DEFAULT_DATA_DIR, available_pairs, load_convs, pair_of, switch_type_short

BINS = ["1 to 2", "3 to 6", "7+"]
WEAKEST = ["Philippines_eng", "Can_Eng", "Malay_eng", "Hindi_eng"]
PAIR_LABEL = {
    "Arabic_eng": "Arabic", "Can_Eng": "Cantonese", "Chinese_eng": "Mandarin", "French_eng": "French",
    "German_Eng": "German", "German_French": "German-French", "Hindi_eng": "Hindi", "Italian_eng": "Italian",
    "Japanese_eng": "Japanese", "Korean_eng": "Korean", "Malay_eng": "Malay", "Philippines_eng": "Filipino",
    "Russian_eng": "Russian", "Spanish_eng": "Spanish", "Vietnamese_eng": "Vietnamese",
}


def ends_with_punct(word: str) -> bool:
    return bool(word) and unicodedata.category(word[-1]).startswith("P")


def prf(y: np.ndarray, pred: np.ndarray) -> tuple[float, float, float]:
    tp = int(((y == 1) & (pred == 1)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="stable")
    r = np.empty(len(x))
    r[order] = np.arange(len(x))
    return r


def join_predictions(path: Path, convs: dict[str, dict]) -> pd.DataFrame:
    """Prediction rows plus the word, its language, the next language, the switch type and the punctuation cue."""
    df = pd.read_csv(path)
    df = df[df["conv_id"].isin(convs)].reset_index(drop=True)
    words, langs, nxt, ctype = [], [], [], []
    for cid, k in zip(df["conv_id"], df["word_idx"]):
        c = convs[cid]
        words.append(c["words"][k])
        langs.append(c["langs"][k])
        nxt.append(c["langs"][k + 1] if k + 1 < len(c["langs"]) else "")
        ctype.append(switch_type_short(c.get("cs_type", "unknown")))
    df["pair"] = [pair_of(c) for c in df["conv_id"]]
    df["word"], df["lang"], df["next_lang"], df["cs_type"] = words, langs, nxt, ctype
    df["punct"] = [ends_with_punct(w) for w in df["word"]]
    return df


def per_pair_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for pair, g in df.groupby("pair"):
        y, pred = g["y_sw"].to_numpy(), g["pred_sw"].to_numpy()
        p, r, f1 = prf(y, pred)
        sw = g[g["y_sw"] == 1]
        row = {"pair": pair, "label": PAIR_LABEL.get(pair, pair), "F1": f1, "P": p, "R": r,
               "switches": len(sw), "short_share": float((sw["y_dur"] == 0).mean()) if len(sw) else np.nan}
        for b, name in enumerate(BINS):
            sb = sw[sw["y_dur"] == b]
            row[f"recall_{b}"] = float(sb["pred_sw"].mean()) if len(sb) else np.nan
        row["punct_share"] = float(sw["punct"].mean()) if len(sw) else np.nan
        rows.append(row)
    return pd.DataFrame(rows).sort_values("F1").reset_index(drop=True)


def punctuation_table(df: pd.DataFrame) -> pd.DataFrame:
    """Switch prediction after words with and without final punctuation, overall and by conversation type.

    cs_type is the dataset's label of the whole conversation (tag, inter- or intra-sentential switching), not of the
    single switch: an "intra" conversation also contains switches at sentence boundaries."""
    rows = []
    for name, g in [("all", df)] + [(t, df[df["cs_type"] == t]) for t in ("tag", "inter", "intra")]:
        for cue, h in ((True, g[g["punct"]]), (False, g[~g["punct"]])):
            y, pred = h["y_sw"].to_numpy(), h["pred_sw"].to_numpy()
            p, r, f1 = prf(y, pred)
            rows.append({"conversation type": name, "word ends in punctuation": "yes" if cue else "no",
                         "positions": len(h), "switch rate": float(y.mean()) if len(y) else np.nan,
                         "share of all switches": float(y.sum() / max(1, g["y_sw"].sum())),
                         "P": p, "R": r, "F1": f1})
    return pd.DataFrame(rows)


def timing_table(df: pd.DataFrame) -> dict:
    """Off-by-one errors: a missed switch with a false alarm on the word before or after it.

    Only false alarms count as the early or late prediction: after a one-word insertion the switch back is a
    true switch on the next word, and predicting it correctly is not a timing error."""
    fn_near = fn = fp_near = fp = 0
    for _, g in df.groupby("conv_id", sort=False):
        g = g.sort_values("word_idx")
        y, pred, k = g["y_sw"].to_numpy(), g["pred_sw"].to_numpy(), g["word_idx"].to_numpy()
        pos_fn, pos_fp = set(k[(y == 1) & (pred == 0)]), set(k[(y == 0) & (pred == 1)])
        fn += len(pos_fn)
        fp += len(pos_fp)
        fn_near += sum(1 for i in pos_fn if i - 1 in pos_fp or i + 1 in pos_fp)
        fp_near += sum(1 for i in pos_fp if i - 1 in pos_fn or i + 1 in pos_fn)
    return {"missed switches": fn, "missed, with a false alarm one word early or late": fn_near,
            "false alarms": fp, "false alarms one word before or after a missed switch": fp_near}


def short_by_punct(df: pd.DataFrame) -> pd.DataFrame:
    """Recall of true switches by run length and punctuation cue, to separate the two effects."""
    sw = df[df["y_sw"] == 1]
    rows = []
    for name, g in [("all pairs", sw), ("four weakest", sw[sw["pair"].isin(WEAKEST)]),
                    ("other eleven", sw[~sw["pair"].isin(WEAKEST)])]:
        for cue in (True, False):
            h = g[g["punct"] == cue]
            row = {"pairs": name, "after punctuation": "yes" if cue else "no", "switches": len(h)}
            for b, label in enumerate(BINS):
                hb = h[h["y_dur"] == b]
                row[f"recall {label}"] = float(hb["pred_sw"].mean()) if len(hb) else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def duration_confusion(df: pd.DataFrame) -> pd.DataFrame:
    sw = df[df["y_dur"] >= 0]
    m = np.zeros((3, 3), dtype=int)
    for t, p in zip(sw["y_dur"], sw["dur_pred"]):
        m[int(t), int(p)] += 1
    out = pd.DataFrame(m, index=[f"true {b}" for b in BINS], columns=[f"pred {b}" for b in BINS])
    out["accuracy"] = np.diag(m) / np.maximum(1, m.sum(1))
    return out


def context(conv: dict, k: int, before: int = 6, after: int = 3) -> str:
    lo, hi = max(0, k - before), min(len(conv["words"]), k + 1 + after)
    parts = []
    for i in range(lo, hi):
        tok = f"{conv['words'][i]}/{conv['langs'][i]}"
        parts.append(f"**[{tok}]**" if i == k else tok)
        if i == k:
            parts.append("|")
    return " ".join(parts)


def samples(df: pd.DataFrame, convs: dict[str, dict], n: int, seed: int = 0) -> str:
    rng = random.Random(seed)
    lines = []
    for pair in WEAKEST:
        g = df[df["pair"] == pair]
        for kind, h in (("missed switch", g[(g["y_sw"] == 1) & (g["pred_sw"] == 0)]),
                        ("false alarm", g[(g["y_sw"] == 0) & (g["pred_sw"] == 1)])):
            idx = rng.sample(list(h.index), min(n, len(h)))
            lines.append(f"\n### {PAIR_LABEL[pair]}: {kind} ({len(h):,} in total, {len(idx)} shown)\n")
            lines.append("| # | p_switch | type | context (word/lang; the scored word in bold, `|` = where the next word comes) | tag error? |")
            lines.append("|---|---|---|---|---|")
            for j, i in enumerate(idx, 1):
                r = df.loc[i]
                lines.append(f"| {j} | {r['p_switch']:.2f} | {r['cs_type']} | {context(convs[r['conv_id']], int(r['word_idx']))} |  |")
    return "\n".join(lines)


def fmt(df: pd.DataFrame, digits: int = 3) -> str:
    def cell(v):
        if isinstance(v, float):
            return "" if np.isnan(v) else f"{v:.{digits}f}"
        return f"{v:,}" if isinstance(v, (int, np.integer)) else str(v)

    head = "| " + " | ".join(str(c) for c in df.columns) + " |"
    sep = "|" + "---|" * len(df.columns)
    return "\n".join([head, sep] + ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)])


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", action="append", required=True, help='"<name>=<path to test_predictions.csv.gz>"')
    ap.add_argument("--data_dir", default=str(DEFAULT_DATA_DIR))
    ap.add_argument("--out", default="results/error_analysis")
    ap.add_argument("--samples", type=int, default=25, help="examples per weak pair and error kind")
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    convs = {c["conv_id"]: c for c in load_convs(args.data_dir, "test", available_pairs(args.data_dir))}
    md = ["# Error analysis (test split)", "",
          "Generated by `final/error_analysis.py` from word-level predictions (`evaluate.py --save_predictions 1`). "
          "A switch is predicted when P(switch) reaches the pair's threshold tuned on dev. "
          "Run length bins: the number of words the new language lasts after the switch.", ""]
    per_pair_all = []
    for spec in args.pred:
        name, path = spec.split("=", 1)
        df = join_predictions(Path(path), convs)
        pp = per_pair_table(df)
        pp.insert(0, "run", name)
        per_pair_all.append(pp)
        r = np.corrcoef(pp["F1"], pp["short_share"])[0, 1]
        rho = np.corrcoef(ranks(pp["F1"].to_numpy()), ranks(pp["short_share"].to_numpy()))[0, 1]
        r_p = np.corrcoef(pp["F1"], pp["punct_share"])[0, 1]
        rho_p = np.corrcoef(ranks(pp["F1"].to_numpy()), ranks(pp["punct_share"].to_numpy()))[0, 1]
        r_sp = np.corrcoef(pp["short_share"], pp["punct_share"])[0, 1]
        sw = df[df["y_sw"] == 1]
        md += [f"## {name}", "",
               f"{len(df):,} scored words, {len(sw):,} true switches. Mean F1 over pairs {pp['F1'].mean():.3f}.", "",
               "### 1. Short switches", "",
               "Recall of true switches by the length of the run that follows (all pairs together): "
               + ", ".join(f"{b} words {sw[sw['y_dur'] == i]['pred_sw'].mean():.3f}" for i, b in enumerate(BINS)) + ".",
               f"Across the 15 pairs, F1 against the share of 1 to 2 word switches: Pearson r = {r:.2f}, "
               f"Spearman rho = {rho:.2f}. F1 against the share of switches that follow a word ending in punctuation: "
               f"r = {r_p:.2f}, rho = {rho_p:.2f}. The two shares correlate with each other at r = {r_sp:.2f}.", "",
               fmt(pp[["label", "F1", "P", "R", "switches", "short_share", "recall_0", "recall_1", "recall_2",
                       "punct_share"]].rename(columns={"recall_0": "recall 1-2", "recall_1": "recall 3-6",
                                                       "recall_2": "recall 7+", "short_share": "share 1-2",
                                                       "punct_share": "share after punct."})), "",
               "### 2. Punctuation", "",
               "Conversation type is the dataset's label of the whole conversation (tag, inter- or intra-sentential "
               "switching), not of each switch.", "",
               fmt(punctuation_table(df)), "",
               "Recall by run length and punctuation cue:", "", fmt(short_by_punct(df)), "",
               "### 3. Timing", ""]
        md += [f"* {k}: {v:,}" for k, v in timing_table(df).items()] + [""]
        md += ["### 4. Duration head at true switches", "", fmt(duration_confusion(df).reset_index().rename(columns={"index": ""})), ""]
        slug = "".join(ch if ch.isalnum() else "_" for ch in name.lower()).strip("_")
        short_by_punct(df).to_csv(out / f"short_by_punct_{slug}.csv", index=False, float_format="%.4f")
        (out / f"samples_{slug}.md").write_text(
            f"# Error samples: {name}\n\nRandom missed switches and false alarms of the four weakest pairs. "
            "Fill in the last column after checking the language tags: yes (a tag is wrong), no, or unsure.\n"
            + samples(df, convs, args.samples) + "\n", encoding="utf-8")
    pd.concat(per_pair_all).to_csv(out / "per_pair.csv", index=False, float_format="%.4f")
    (out / "error_analysis.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
