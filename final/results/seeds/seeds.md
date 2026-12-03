# Repeated runs: mean and standard deviation over seeds (test split)

Standard deviation over runs with ddof = 1. sigma is the spread of the 15 per-pair F1 values within one run.

| group | runs (seeds) | F1 | sigma | F1 at 0.5 | duration acc | F1 tag | F1 inter | F1 intra | train min per run |
|---|---|---|---|---|---|---|---|---|---|
| Model A (XLM-R, causal) | 3 (42, 1, 2) | 0.784 ± 0.001 | 0.070 ± 0.000 | 0.715 ± 0.001 | 0.694 ± 0.001 | 0.843 ± 0.000 | 0.834 ± 0.001 | 0.680 ± 0.000 | 10 / 41 / 42 |
| Model B (Qwen2.5-0.5B) | 3 (42, 1, 2) | 0.807 ± 0.001 | 0.063 ± 0.000 | 0.745 ± 0.002 | 0.704 ± 0.000 | 0.861 ± 0.000 | 0.855 ± 0.001 | 0.712 ± 0.002 | 59 / 134 / 135 |

## Single runs

| group | seed | run | F1 | sigma | F1 at 0.5 | duration acc | F1 tag | F1 inter | F1 intra |
|---|---|---|---|---|---|---|---|---|---|
| Model A (XLM-R, causal) | 42 | `model_a_xlmr_local` | 0.7839 | 0.0697 | 0.7134 | 0.6938 | 0.8426 | 0.8342 | 0.6802 |
| Model A (XLM-R, causal) | 1 | `a_seed1` | 0.7831 | 0.0698 | 0.7148 | 0.6935 | 0.8425 | 0.8322 | 0.6794 |
| Model A (XLM-R, causal) | 2 | `a_seed2` | 0.7844 | 0.0697 | 0.7155 | 0.6948 | 0.8432 | 0.8348 | 0.6802 |
| Model B (Qwen2.5-0.5B) | 42 | `model_b_qwen_local` | 0.8067 | 0.0629 | 0.7432 | 0.7042 | 0.8604 | 0.8543 | 0.7111 |
| Model B (Qwen2.5-0.5B) | 1 | `b_seed1` | 0.8070 | 0.0633 | 0.7462 | 0.7043 | 0.8610 | 0.8560 | 0.7095 |
| Model B (Qwen2.5-0.5B) | 2 | `b_seed2` | 0.8077 | 0.0624 | 0.7456 | 0.7039 | 0.8604 | 0.8558 | 0.7139 |
