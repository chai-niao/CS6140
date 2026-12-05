# Final stage

Repeated runs, ablations and error analysis for the final report. Training and evaluation use the code in
[`../update2`](../update2/README.md); the scripts here only read result files (no model is loaded), except
`demo.py`, which needs a trained checkpoint and a GPU.

## Experiments

All runs use the configuration of Update 2 (two epochs over all training data, per-pair thresholds tuned on dev).
Seed 42 comes from Update 2 (`../update2/results/run_logs`); seeds 1 and 2 and the new experiments ran on Kaggle T4
GPUs with the plans in [`../update2/kaggle/plans`](../update2/kaggle/plans) (`final_*.json`).

| Run (`results/run_logs/`) | What it is |
|---|---|
| `a_seed1`, `a_seed2` | Model A (XLM-R + causal mask), also evaluated without the mask (`eval_bidirectional.json`) |
| `b_seed1`, `b_seed2` | Model B (Qwen2.5-0.5B) |
| `bidir_seed1`, `bidir_seed2` | XLM-R trained without the mask, also evaluated with it (`eval_causal.json`) |
| `a_nopunct` | Model A with the punctuation at the edges of every word stripped in all splits (`--strip_punct 1`) |
| `b_lam0`, `b_lam05` | Model B with `--lambda_duration 0` and `0.5` |
| `b_noweights` | Model B without class weights (`--switch_weight none --duration_weight none`) |

`results/kernel_logs/` holds the Kaggle notebook logs. Word-level predictions (`test_predictions.csv.gz`) are not
committed, because they contain labels derived from the gated dataset; rerun `evaluate.py --save_predictions 1` to
recreate them.

## Scripts

```bash
# mean and standard deviation over seeds, overall and per pair
python aggregate.py --group "Model A (XLM-R, causal)=../update2/results/run_logs/model_a_xlmr_local,results/run_logs/a_seed1,results/run_logs/a_seed2" \
                    --group "Model B (Qwen2.5-0.5B)=../update2/results/run_logs/model_b_qwen_local,results/run_logs/b_seed1,results/run_logs/b_seed2" \
                    --out results/seeds
# the same for the attention ablation; "@causal" reads the evaluation of a run under another mask
python aggregate.py --group "train bidirectional, test causal=../update2/results/run_logs/attention_train_bidirectional_explorer@causal,results/run_logs/bidir_seed1@causal,results/run_logs/bidir_seed2@causal" \
                    --group "train causal, test causal=../update2/results/run_logs/attention_train_causal_explorer,results/run_logs/a_seed1,results/run_logs/a_seed2" \
                    --out results/ablation
# error analysis from word-level predictions (needs update1/data_processed)
python error_analysis.py --pred "Model B seed 1=results/run_logs/b_seed1/test_predictions.csv.gz" \
                         --pred "Model A seed 1=results/run_logs/a_seed1/test_predictions.csv.gz" \
                         --pred "Model A without punctuation=results/run_logs/a_nopunct/test_predictions.csv.gz"
# figures of the report
python plots_final.py
# performance JSONs of the submission (from the same result files as seeds.md and the slides)
python export_performance.py
# streaming demo: prints P(switch) after every word (needs a checkpoint)
python demo.py --run_dir <run with model.pt> --pair Spanish_eng --text "Cuando termine mi maestría, I will invest in sustainable projects."
# the same in the browser, both models side by side; play a sentence or type live (http://127.0.0.1:7860).
# The language pair is detected from the text, and words are split as in the training data (no spaces needed in
# Mandarin, Cantonese or Japanese)
# expects model.pt, config.json and summary.json in runs/model_a and runs/model_b (ignored by git)
python demo_gui.py
```

## Results

| Folder | Content |
|---|---|
| `results/seeds/` | `seeds.md`: Models A and B over three seeds; `per_pair_seeds.csv`: per-pair mean and standard deviation |
| `results/ablation/` | the attention ablation over three seeds |
| `results/error_analysis/` | `error_analysis.md` (recall by run length, punctuation, timing, duration confusion), `per_pair.csv`, `manual_audit_summary.md` (200 sampled errors of the four weakest pairs checked for tagging errors). The error samples quote the gated data and are written locally by `error_analysis.py`, not committed |
| `results/figures/` | `f1_by_pair_seeds.png`, `punct_ablation.png` |
| `results/performance/` | Performance JSONs (`export_performance.py`): `summary.json` (final F1 and duration accuracy, sigma and the lowest-variance model, the multitask comparison), `baseline.json`, `model_a_xlmr.json` and `model_b_qwen.json` (overall and per pair, every seed, thresholds), `ablations.json` (attention mask, punctuation, loss weighting) |

Key numbers (test split, mean over 15 pairs):

| | F1 | sigma |
|---|---|---|
| Naive baseline | 0.644 | 0.068 |
| Model A, 3 seeds | 0.784 ± 0.001 | 0.070 |
| Model B, 3 seeds | 0.807 ± 0.001 | 0.063 |
| XLM-R trained without the mask, tested with it, 3 seeds | 0.582 ± 0.032 | 0.069 |
| XLM-R trained and tested without the mask, 3 seeds (not streaming) | 0.973 ± 0.000 | 0.023 |
| Model A without punctuation (seed 42) | 0.671 | 0.052 |
| Model B without class weights (seed 42) | 0.806 | 0.064 |
| Model B, switch head only (lambda_duration = 0, seed 42) | 0.811 | 0.061 |
| Model B, lambda_duration = 0.5 (seed 42) | 0.810 | 0.062 |

Error analysis of Model B (seed 1): recall is 0.65, 0.79 and 0.89 for switches into runs of 1 to 2, 3 to 6 and 7+
words; F1 is 0.91 after a word ending in punctuation and 0.58 elsewhere; across pairs, F1 correlates with the share
of switches after punctuation at r = 0.89. In the manual audit, 16 of 200 sampled errors of the four weakest pairs
are tagging errors and 24 depend on proper nouns.
