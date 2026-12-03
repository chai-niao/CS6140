"""Aggregate repeated runs (seeds) into mean and standard deviation, overall and per pair.

    python aggregate.py --group "Model A=../update2/results/run_logs/model_a_xlmr_local,runs/a_seed1,runs/a_seed2" \
                        --group "Model B=...,...,..." \
                        --group "trained without mask, tested with it=runs/bidir_seed1@causal,..." \
                        --out results/seeds

A run directory is read from summary.json ("test") and test_metrics.csv. With the suffix @<attention>, the run's
evaluation under that test-time attention is read instead (eval_<attention>.json, test_metrics_eval_<attention>.csv,
written by update2/evaluate.py --attention <attention>).

Writes <out>/seeds.md (mean, standard deviation over runs and the single values) and <out>/per_pair_seeds.csv
(per pair: mean and standard deviation of F1 over the runs of every group).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

METRICS = [("mean_F1", "F1"), ("sigma_F1", "sigma"), ("mean_F1_at_0.5", "F1 at 0.5"), ("mean_dur_acc", "duration acc"),
           ("mean_F1_tag", "F1 tag"), ("mean_F1_inter", "F1 inter"), ("mean_F1_intra", "F1 intra")]


def read_run(spec: str) -> tuple[dict, pd.DataFrame, float | None, str]:
    path, _, attention = spec.partition("@")
    run = Path(path)
    if attention:
        summary = json.loads((run / f"eval_{attention}.json").read_text())["summary"]
        pairs = pd.read_csv(run / f"test_metrics_eval_{attention}.csv")
    else:
        summary = json.loads((run / "summary.json").read_text())["test"]
        pairs = pd.read_csv(run / "test_metrics.csv")
    full = json.loads((run / "summary.json").read_text())
    return summary, pairs, full.get("train_minutes"), str(json.loads((run / "config.json").read_text()).get("seed", "?"))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--group", action="append", required=True, help='"<name>=<run dir>[@attention],<run dir>,..."')
    ap.add_argument("--out", default="results/seeds")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    lines = ["# Repeated runs: mean and standard deviation over seeds (test split)", "",
             "Standard deviation over runs with ddof = 1. sigma is the spread of the 15 per-pair F1 values within one run.", "",
             "| group | runs (seeds) | " + " | ".join(label for _, label in METRICS) + " | train min per run |",
             "|---|---|" + "---|" * (len(METRICS) + 1)]
    detail = ["", "## Single runs", "", "| group | seed | run | " + " | ".join(label for _, label in METRICS) + " |",
              "|---|---|---|" + "---|" * len(METRICS)]
    per_pair = []
    for g in args.group:
        name, spec_text = g.split("=", 1)
        specs = [s.strip() for s in spec_text.split(",") if s.strip()]  # a stray comma must not shift the run names
        runs = [read_run(s) for s in specs]
        vals = {k: np.array([r[0][k] for r in runs], dtype=float) for k, _ in METRICS}
        mins = [r[2] for r in runs if r[2] is not None]

        def ms(v: np.ndarray) -> str:
            return f"{v.mean():.3f} ± {v.std(ddof=1):.3f}" if len(v) > 1 else f"{v.mean():.3f}"

        seeds = ", ".join(r[3] for r in runs)
        # runs may come from different GPUs, so the minutes are listed per run, not averaged
        minutes = " / ".join(f"{m:.0f}" for m in mins)
        lines.append(f"| {name} | {len(runs)} ({seeds}) | " + " | ".join(ms(vals[k]) for k, _ in METRICS)
                     + f" | {minutes} |")
        for spec, r in zip(specs, runs):
            detail.append(f"| {name} | {r[3]} | `{Path(spec.split('@')[0]).name}{'@' + spec.split('@')[1] if '@' in spec else ''}` | "
                          + " | ".join(f"{r[0][k]:.4f}" for k, _ in METRICS) + " |")
        f1 = pd.concat([r[1].set_index("pair")["F1"].rename(i) for i, r in enumerate(runs)], axis=1)
        per_pair.append(pd.DataFrame({"group": name, "pair": f1.index, "F1_mean": f1.mean(axis=1).values,
                                      "F1_std": f1.std(axis=1, ddof=1).values if len(runs) > 1 else np.nan,
                                      "runs": len(runs)}))
    pp = pd.concat(per_pair)
    pp.to_csv(out / "per_pair_seeds.csv", index=False, float_format="%.4f")
    text = "\n".join(lines + detail) + "\n"
    (out / "seeds.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
