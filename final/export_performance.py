"""Write the performance JSONs of the final submission from the result files (no model is loaded).

    python export_performance.py                      # writes results/performance/*.json

Files:
  baseline.json        naive baseline P(switch | current word), per pair
  model_a_xlmr.json    Model A, XLM-R base + causal mask, 3 seeds: overall and per pair
  model_b_qwen.json    Model B, Qwen2.5-0.5B, 3 seeds: overall and per pair
  ablations.json       attention mask, punctuation, loss weighting (all data and the Update 2 subset sweep)
  summary.json         the headline numbers: final F1 and duration accuracy, sigma and the lowest-variance model,
                       the multitask comparison, and where every number comes from

Every value is read from the run logs that seeds.md and the slides use: update2/results/run_logs (seed 42 and the
Update 2 experiments) and final/results/run_logs (seeds 1 and 2, final-stage ablations).
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

from aggregate import read_run

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
U2 = ROOT / "update2" / "results" / "run_logs"
FIN = HERE / "results" / "run_logs"
SCHEMA = "cs6140-team9-performance/1"

PROTOCOL = {
    "split": "test (80/10/10 by conversation; duplicates removed from evaluation: 7 dev conversations that also occur "
             "in train and 8 test conversations that also occur in train or dev)",
    "anticipatory_f1": "F1 of the switch class y_sw(t) = [lang(x_{t+1}) != lang(x_t)], predicted after word t from "
                       "words 1..t only; decision threshold tuned per pair on dev and frozen for test",
    "f1_at_0.5": "the same F1 with a fixed threshold of 0.5 for every pair",
    "duration_accuracy": "accuracy of the duration head (run length of the new language: 1-2, 3-6 or 7+ words) at "
                         "the positions where a switch really happens",
    "sigma_universality": "population standard deviation of the 15 per-pair anticipatory F1 values (lower = more universal)",
    "f1_by_conversation_type": "F1 over the conversations the dataset labels tag, inter- or intra-sentential "
                               "(a label of the whole conversation, not of each switch)",
    "std_over_seeds": "sample standard deviation (ddof = 1) of a value over the seeds",
}

MODELS = {
    "model_a_xlmr": {
        "name": "Model A: XLM-R base + causal mask",
        "backbone": "xlm-roberta-base", "parameters": 277_500_000, "attention": "causal mask (config.is_decoder = True)",
        "runs": [U2 / "model_a_xlmr_local", FIN / "a_seed1", FIN / "a_seed2"],
    },
    "model_b_qwen": {
        "name": "Model B: Qwen2.5-0.5B",
        "backbone": "Qwen/Qwen2.5-0.5B", "parameters": 494_000_000, "attention": "causal by construction (decoder)",
        "runs": [U2 / "model_b_qwen_local", FIN / "b_seed1", FIN / "b_seed2"],
    },
}
SUMMARY_KEYS = {"anticipatory_f1": "mean_F1", "sigma_universality": "sigma_F1", "f1_at_0.5": "mean_F1_at_0.5",
                "duration_accuracy": "mean_dur_acc"}
TYPE_KEYS = {"tag": "mean_F1_tag", "inter": "mean_F1_inter", "intra": "mean_F1_intra"}


def r4(x: float) -> float:
    return round(float(x), 4)


def stats(values: list[float]) -> dict:
    out = {"mean": r4(statistics.fmean(values))}
    if len(values) > 1:
        out["std_over_seeds"] = r4(statistics.stdev(values))
    return out


def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def load(spec: Path | str) -> dict:
    """One run (or a run evaluated under another attention, "<dir>@<attention>") with its seed and per-pair rows."""
    spec = str(spec)
    summary, pairs, minutes, seed = read_run(spec)
    run_dir = Path(spec.split("@")[0])
    full = json.loads((run_dir / "summary.json").read_text())
    if "@" in spec:
        attention = spec.split("@")[1]
        thresholds = json.loads((run_dir / f"eval_{attention}.json").read_text()).get("thresholds", {})
    else:
        thresholds = full.get("thresholds", {})
    return {"spec": spec, "seed": seed, "summary": summary, "pairs": pairs.set_index("pair"), "minutes": minutes,
            "thresholds": thresholds, "full": full}


def headline(runs: list[dict]) -> dict:
    out = {name: stats([r["summary"][key] for r in runs]) for name, key in SUMMARY_KEYS.items()}
    for name in ("anticipatory_f1", "sigma_universality"):
        out[name]["per_seed"] = {r["seed"]: r4(r["summary"][SUMMARY_KEYS[name]]) for r in runs}
    out["f1_by_conversation_type"] = {t: stats([r["summary"][k] for r in runs])["mean"] for t, k in TYPE_KEYS.items()}
    return out


def model_file(key: str, meta: dict) -> dict:
    runs = [load(p) for p in meta["runs"]]
    pairs = list(runs[0]["pairs"].index)
    per_pair = {}
    for p in pairs:
        rows = [r["pairs"].loc[p] for r in runs]
        per_pair[p] = {
            "anticipatory_f1": {**stats([row["F1"] for row in rows]),
                                "per_seed": {r["seed"]: r4(row["F1"]) for r, row in zip(runs, rows)}},
            "precision": stats([row["P"] for row in rows])["mean"],
            "recall": stats([row["R"] for row in rows])["mean"],
            "f1_at_0.5": stats([row["F1_at_0.5"] for row in rows])["mean"],
            "duration_accuracy": stats([row["dur_acc"] for row in rows]),
            "threshold_per_seed": {r["seed"]: r["thresholds"].get(p) for r in runs},
            "scored_words": int(rows[0]["positions"]),
            "switch_rate": r4(rows[0]["switch_rate_%"] / 100),
        }
    means = {p: v["anticipatory_f1"]["mean"] for p, v in per_pair.items()}
    worst, best = min(means, key=means.get), max(means, key=means.get)
    return {
        "schema": SCHEMA, "model": key, "name": meta["name"], "backbone": meta["backbone"],
        "parameters": meta["parameters"], "attention": meta["attention"],
        "training": {k: runs[0]["full"].get(k) for k in ("epochs", "max_len", "stride", "lambda_switch",
                                                          "lambda_duration", "switch_weight", "duration_weight")},
        "seeds": [r["seed"] for r in runs], "n_pairs": len(pairs), "protocol": PROTOCOL,
        "overall": {**headline(runs), "weakest_pair": {"pair": worst, "anticipatory_f1": means[worst]},
                    "strongest_pair": {"pair": best, "anticipatory_f1": means[best]},
                    "worst_to_best_gap": r4(means[best] - means[worst])},
        "per_pair": per_pair,
        "runs": [{"seed": r["seed"], "source": rel(Path(r["spec"])), "train_minutes": r["minutes"],
                  "steps": r["full"].get("steps"), "best_step": r["full"].get("best_step"),
                  "peak_gpu_memory_gb": r["full"].get("peak_gpu_memory_gb")} for r in runs],
    }


def baseline_file() -> dict:
    path = ROOT / "update2" / "results" / "baseline_f1_dedup.csv"
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    f1 = [float(r["F1_token"]) for r in rows]
    return {
        "schema": SCHEMA, "model": "baseline",
        "name": "Naive baseline: P(switch | current word), token as is", "parameters": 0,
        "description": "Switch probability of the current word, counted on train; threshold tuned per pair on dev. "
                       "Duration: the most frequent run-length bin after the current word.",
        "n_pairs": len(rows), "protocol": PROTOCOL,
        "overall": {"anticipatory_f1": {"mean": r4(statistics.fmean(f1))},
                    "sigma_universality": {"mean": r4(statistics.pstdev(f1))},
                    "duration_accuracy": {"mean": r4(statistics.fmean(float(r["dur_acc_token"]) for r in rows))},
                    "duration_accuracy_majority_bin": r4(statistics.fmean(float(r["dur_acc_majority"]) for r in rows)),
                    "anticipatory_f1_without_punctuation": r4(statistics.fmean(float(r["F1_token_nopunct"]) for r in rows))},
        "per_pair": {r["pair"]: {"anticipatory_f1": r4(float(r["F1_token"])), "precision": r4(float(r["P_token"])),
                                 "recall": r4(float(r["R_token"])), "threshold": float(r["threshold_token"]),
                                 "duration_accuracy": r4(float(r["dur_acc_token"])),
                                 "anticipatory_f1_without_punctuation": r4(float(r["F1_token_nopunct"])),
                                 "scored_words": int(r["test_positions"]),
                                 "switch_rate": r4(float(r["switch_rate_%"]) / 100)} for r in rows},
        "source": rel(path),
    }


def experiment(name: str, specs: list, note: str = "") -> dict:
    runs = [load(s) for s in specs]
    out = {"setting": name, "seeds": [r["seed"] for r in runs], **headline(runs),
           "sources": [rel(Path(r["spec"].split("@")[0])) + ("@" + r["spec"].split("@")[1] if "@" in r["spec"] else "")
                       for r in runs]}
    if note:
        out["note"] = note
    return out


def ablations_file() -> dict:
    a_runs = MODELS["model_a_xlmr"]["runs"]
    return {
        "schema": SCHEMA, "protocol": PROTOCOL,
        "attention_mask": {
            "question": "What happens to XLM-R trained without the causal mask and tested with it? (Update 1 feedback)",
            "results": [
                experiment("train without mask, test with mask (streaming)",
                           [f"{U2 / 'attention_train_bidirectional_explorer'}@causal",
                            f"{FIN / 'bidir_seed1'}@causal", f"{FIN / 'bidir_seed2'}@causal"]),
                experiment("train with mask, test with mask (streaming)",
                           [U2 / "attention_train_causal_explorer", FIN / "a_seed1", FIN / "a_seed2"]),
                experiment("train with mask, test without mask (not streaming: reads the next words)",
                           [f"{U2 / 'attention_train_causal_explorer'}@bidirectional",
                            f"{FIN / 'a_seed1'}@bidirectional", f"{FIN / 'a_seed2'}@bidirectional"]),
                experiment("train without mask, test without mask (not streaming: reads the next words)",
                           [U2 / "attention_train_bidirectional_explorer", FIN / "bidir_seed1", FIN / "bidir_seed2"]),
            ],
        },
        "punctuation": {
            "question": "How much of the F1 comes from punctuation at the end of the current word?",
            "results": [experiment("Model A, with punctuation", a_runs),
                        experiment("Model A, punctuation stripped in training and test", [FIN / "a_nopunct"])],
        },
        "loss_weighting_all_data": {
            "question": "Does the duration task cost switch F1 when Model B is trained on all data?",
            "results": [
                experiment("Model B, lambda_duration = 0 (switch head only)", [FIN / "b_lam0"],
                           note="the duration head is not trained, so its accuracy is meaningless"),
                experiment("Model B, lambda_duration = 0.5", [FIN / "b_lam05"]),
                experiment("Model B, lambda_duration = 1 (main setting)", MODELS["model_b_qwen"]["runs"]),
                experiment("Model B, lambda_duration = 1, no class weights", [FIN / "b_noweights"]),
            ],
        },
        "loss_weighting_subset": {
            "question": "Update 2 sweep: Model A on 2,000 training conversations per pair, 1 epoch",
            "results": [
                experiment("lambda_duration = 0 (switch head only)", [U2 / "sweep_lam0"],
                           note="the duration head is not trained, so its accuracy is meaningless"),
                experiment("lambda_duration = 0.5", [U2 / "sweep_lam05"]),
                experiment("lambda_duration = 1", [U2 / "sweep_lam1"]),
                experiment("lambda_duration = 2", [U2 / "sweep_lam2"]),
                experiment("lambda_duration = 1, no class weights", [U2 / "sweep_lam1_noweight"]),
                experiment("duration head only (lambda_switch = 0)", [U2 / "sweep_dur_only"],
                           note="the switch head is not trained, so its F1 is meaningless"),
            ],
        },
    }


def summary_file(base: dict, models: dict, abl: dict) -> dict:
    table = {"baseline": base["overall"], **{k: v["overall"] for k, v in models.items()}}
    sigma = {k: v["sigma_universality"]["mean"] for k, v in table.items()}
    lw = {r["setting"]: r for r in abl["loss_weighting_all_data"]["results"]}
    sub = {r["setting"]: r for r in abl["loss_weighting_subset"]["results"]}
    switch_only = lw["Model B, lambda_duration = 0 (switch head only)"]["anticipatory_f1"]["mean"]
    multitask = lw["Model B, lambda_duration = 1 (main setting)"]["anticipatory_f1"]["mean"]
    return {
        "schema": SCHEMA, "split": PROTOCOL["split"], "n_pairs": 15,
        "final_performance": {k: {"anticipatory_f1": v["anticipatory_f1"], "duration_accuracy": v["duration_accuracy"],
                                  "sigma_universality": v["sigma_universality"]} for k, v in table.items()},
        "lowest_variance_model": min(sigma, key=sigma.get),
        "sigma_by_model": sigma,
        "multitask": {
            "switch_f1_cost_of_duration_head_all_data": r4(switch_only - multitask),
            "switch_f1_cost_of_duration_head_subset": r4(sub["lambda_duration = 0 (switch head only)"]["anticipatory_f1"]["mean"]
                                                         - sub["lambda_duration = 1"]["anticipatory_f1"]["mean"]),
            "duration_accuracy_duration_only_subset": sub["duration head only (lambda_switch = 0)"]["duration_accuracy"]["mean"],
            "duration_accuracy_multitask_subset": sub["lambda_duration = 1"]["duration_accuracy"]["mean"],
            "duration_accuracy_majority_bin": base["overall"]["duration_accuracy_majority_bin"],
        },
        "files": {"baseline": "baseline.json", **{k: f"{k}.json" for k in models}, "ablations": "ablations.json"},
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(HERE / "results" / "performance"))
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    base = baseline_file()
    models = {k: model_file(k, meta) for k, meta in MODELS.items()}
    abl = ablations_file()
    files = {"baseline.json": base, **{f"{k}.json": v for k, v in models.items()}, "ablations.json": abl,
             "summary.json": summary_file(base, models, abl)}
    for name, data in files.items():
        (out / name).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(files["summary.json"], indent=2))
    print(f"wrote {', '.join(files)} to {out}")


if __name__ == "__main__":
    main()
