"""Figures of the final report, drawn from result files only (no model is loaded).

    python plots_final.py --out results/figures

f1_by_pair_seeds.png   Anticipatory F1 per pair: naive baseline, Model A and Model B (mean over 3 seeds, error bar =
                       standard deviation over seeds). Reads results/seeds/per_pair_seeds.csv (aggregate.py).
punct_ablation.png     Model A per pair (mean over seeds) and Model A without punctuation (results/run_logs/a_nopunct),
                       rows sorted by the share of test switches that follow a word ending in punctuation
                       (results/error_analysis/per_pair.csv, error_analysis.py).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import setup_path  # noqa: E402

TEAL, ORANGE, SLATE, GRAY = "#00897B", "#E38B2C", "#5B6472", "#B8B8B8"
INK, MUTED = "#222222", "#6B6B6B"
LABEL = {"Arabic_eng": "Arabic", "Can_Eng": "Cantonese", "Chinese_eng": "Mandarin", "French_eng": "French",
         "German_Eng": "German", "German_French": "German-French", "Hindi_eng": "Hindi", "Italian_eng": "Italian",
         "Japanese_eng": "Japanese", "Korean_eng": "Korean", "Malay_eng": "Malay", "Philippines_eng": "Filipino",
         "Russian_eng": "Russian", "Spanish_eng": "Spanish", "Vietnamese_eng": "Vietnamese"}
SHORT = {"Model A": "XLM-R, 3 seeds", "Model B": "Qwen2.5-0.5B, 3 seeds"}
HERE = Path(__file__).resolve().parent
BASELINE = setup_path.UPDATE2_DIR / "results" / "baseline_f1_dedup.csv"

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Calibri", "Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#E6E6E6", "grid.linewidth": 0.6,
    "xtick.color": INK, "ytick.color": INK, "legend.frameon": False,
})


def f1_by_pair(seeds_csv: Path, out: Path) -> None:
    seeds = pd.read_csv(seeds_csv)
    groups = list(dict.fromkeys(seeds["group"]))
    base = pd.read_csv(BASELINE).set_index("pair")["F1_token"]
    first = seeds[seeds["group"] == groups[0]].set_index("pair")
    order = first["F1_mean"].sort_values().index
    series = [("naive baseline", base.reindex(order).values, None, GRAY)]
    for g, color in zip(groups, (TEAL, ORANGE)):
        t = seeds[seeds["group"] == g].set_index("pair").reindex(order)
        series.append((f"{g.split(' (')[0]}, {SHORT.get(g.split(' (')[0], '')}", t["F1_mean"].values, t["F1_std"].values, color))
    width = 0.8 / len(series)
    x = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(11, 3.8))
    for j, (name, mean, std, color) in enumerate(series):
        kw = {"hatch": "////", "edgecolor": "white"} if std is None else {"edgecolor": "white"}
        ax.bar(x + (j - (len(series) - 1) / 2) * width, mean, width=width * 0.92, color=color, linewidth=0.5,
               label=f"{name}: mean {np.mean(mean):.3f}", **kw)
        if std is not None:
            ax.errorbar(x + (j - (len(series) - 1) / 2) * width, mean, yerr=std, fmt="none", ecolor=INK,
                        elinewidth=0.8, capsize=2)
    ax.set_xticks(x)
    ax.set_xticklabels([LABEL.get(p, p) for p in order], rotation=35, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Anticipatory F1 (test split)")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=len(series), borderaxespad=0.2)
    ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def punct_ablation(seeds_csv: Path, nopunct_run: Path, per_pair_csv: Path, out: Path) -> None:
    """Dumbbell per pair: Model A (mean over seeds) and Model A trained and tested without punctuation.

    Rows are sorted by the share of test switches that follow a word ending in punctuation (from error_analysis.py).
    """
    seeds = pd.read_csv(seeds_csv)
    a = seeds[seeds["group"] == next(g for g in seeds["group"] if g.startswith("Model A"))].set_index("pair")["F1_mean"]
    b = pd.read_csv(nopunct_run / "test_metrics.csv").set_index("pair")["F1"]
    share = pd.read_csv(per_pair_csv).drop_duplicates("pair").set_index("pair")["punct_share"]
    order = share.sort_values().index
    a, b, share = a.reindex(order), b.reindex(order), share.reindex(order)
    y = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    ax.hlines(y, b, a, color=GRAY, linewidth=2, zorder=1)
    ax.scatter(a, y, s=40, color=TEAL, edgecolor="white", linewidth=1.5, zorder=3, label="with punctuation (mean of 3 seeds)")
    ax.scatter(b, y, s=40, color=SLATE, marker="s", edgecolor="white", linewidth=1.5, zorder=3,
               label="punctuation stripped in training and test")
    for i, p in enumerate(order):
        ax.annotate(f"-{a[p] - b[p]:.2f}", (a[p], i), xytext=(6, 0), textcoords="offset points", va="center",
                    fontsize=7.5, color=MUTED)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{LABEL.get(p, p)}  {100 * share[p]:.0f}%" for p in order])
    ax.set_xlabel("Anticipatory F1 of Model A (test split)")
    ax.set_ylabel("Pair and share of switches after punctuation")
    ax.set_xlim(0.55, 0.93)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=1, borderaxespad=0.2)
    ax.set_axisbelow(True)
    d = a - b
    print(f"punct_ablation: mean F1 {a.mean():.3f} -> {b.mean():.3f} (drop {d.mean():.3f}); sigma {a.std(ddof=0):.3f} -> "
          f"{b.std(ddof=0):.3f}; r(F1, share) {np.corrcoef(share, a)[0, 1]:.2f} -> {np.corrcoef(share, b)[0, 1]:.2f}; "
          f"r(drop, share) {np.corrcoef(share, d)[0, 1]:.2f}")
    print("drops:", {LABEL[p]: round(v, 3) for p, v in d.sort_values().items()})
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", default=str(HERE / "results" / "seeds" / "per_pair_seeds.csv"))
    ap.add_argument("--errors", default=str(HERE / "results" / "error_analysis" / "per_pair.csv"))
    ap.add_argument("--nopunct", default=str(HERE / "results" / "run_logs" / "a_nopunct"))
    ap.add_argument("--out", default=str(HERE / "results" / "figures"))
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    f1_by_pair(Path(args.seeds), out / "f1_by_pair_seeds.png")
    punct_ablation(Path(args.seeds), Path(args.nopunct), Path(args.errors), out / "punct_ablation.png")
    print(f"wrote {out}/f1_by_pair_seeds.png, {out}/punct_ablation.png")


if __name__ == "__main__":
    main()
