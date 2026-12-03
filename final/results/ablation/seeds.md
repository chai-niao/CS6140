# Repeated runs: mean and standard deviation over seeds (test split)

Standard deviation over runs with ddof = 1. sigma is the spread of the 15 per-pair F1 values within one run.

| group | runs (seeds) | F1 | sigma | F1 at 0.5 | duration acc | F1 tag | F1 inter | F1 intra | train min per run |
|---|---|---|---|---|---|---|---|---|---|
| train bidirectional, test causal | 3 (42, 1, 2) | 0.582 ± 0.032 | 0.069 ± 0.017 | 0.525 ± 0.009 | 0.397 ± 0.117 | 0.607 ± 0.064 | 0.679 ± 0.009 | 0.460 ± 0.024 | 10 / 42 / 41 |
| train causal, test causal | 3 (42, 1, 2) | 0.784 ± 0.001 | 0.070 ± 0.000 | 0.715 ± 0.001 | 0.695 ± 0.001 | 0.843 ± 0.000 | 0.834 ± 0.001 | 0.680 ± 0.000 | 10 / 41 / 42 |
| train causal, test bidirectional | 3 (42, 1, 2) | 0.818 ± 0.005 | 0.059 ± 0.001 | 0.756 ± 0.007 | 0.697 ± 0.015 | 0.870 ± 0.001 | 0.848 ± 0.005 | 0.739 ± 0.008 | 10 / 41 / 42 |
| train bidirectional, test bidirectional | 3 (42, 1, 2) | 0.973 ± 0.000 | 0.023 ± 0.000 | 0.961 ± 0.001 | 0.988 ± 0.000 | 0.977 ± 0.001 | 0.967 ± 0.000 | 0.972 ± 0.000 | 10 / 42 / 41 |

## Single runs

| group | seed | run | F1 | sigma | F1 at 0.5 | duration acc | F1 tag | F1 inter | F1 intra |
|---|---|---|---|---|---|---|---|---|---|
| train bidirectional, test causal | 42 | `attention_train_bidirectional_explorer@causal` | 0.6152 | 0.0870 | 0.5166 | 0.3109 | 0.6773 | 0.6858 | 0.4826 |
| train bidirectional, test causal | 1 | `bidir_seed1@causal` | 0.5522 | 0.0539 | 0.5225 | 0.5296 | 0.5515 | 0.6690 | 0.4351 |
| train bidirectional, test causal | 2 | `bidir_seed2@causal` | 0.5792 | 0.0650 | 0.5348 | 0.3492 | 0.5927 | 0.6817 | 0.4627 |
| train causal, test causal | 42 | `attention_train_causal_explorer` | 0.7843 | 0.0690 | 0.7138 | 0.6953 | 0.8433 | 0.8343 | 0.6801 |
| train causal, test causal | 1 | `a_seed1` | 0.7831 | 0.0698 | 0.7148 | 0.6935 | 0.8425 | 0.8322 | 0.6794 |
| train causal, test causal | 2 | `a_seed2` | 0.7844 | 0.0697 | 0.7155 | 0.6948 | 0.8432 | 0.8348 | 0.6802 |
| train causal, test bidirectional | 42 | `attention_train_causal_explorer@bidirectional` | 0.8129 | 0.0589 | 0.7503 | 0.6804 | 0.8694 | 0.8430 | 0.7309 |
| train causal, test bidirectional | 1 | `a_seed1@bidirectional` | 0.8228 | 0.0593 | 0.7631 | 0.7018 | 0.8713 | 0.8523 | 0.7467 |
| train causal, test bidirectional | 2 | `a_seed2@bidirectional` | 0.8182 | 0.0601 | 0.7543 | 0.7093 | 0.8692 | 0.8498 | 0.7407 |
| train bidirectional, test bidirectional | 42 | `attention_train_bidirectional_explorer` | 0.9722 | 0.0235 | 0.9605 | 0.9882 | 0.9762 | 0.9669 | 0.9722 |
| train bidirectional, test bidirectional | 1 | `bidir_seed1` | 0.9730 | 0.0234 | 0.9620 | 0.9886 | 0.9776 | 0.9669 | 0.9729 |
| train bidirectional, test bidirectional | 2 | `bidir_seed2` | 0.9726 | 0.0236 | 0.9608 | 0.9883 | 0.9771 | 0.9669 | 0.9723 |
