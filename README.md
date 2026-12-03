# Predictive Multitask Learning for Streaming Code-Switching

CS6140 Machine Learning, Fall 2026, Team 9: Yutao Zheng, Yuhao Song, Xinyi Hu, Xingchen Liu.

A streaming system, such as live captioning, receives a code-switched conversation one word at a time.
After every word we predict two things about the next word, using only the words so far:

1. **Switch**: will the next word be in the other language?
2. **Duration**: if it switches, how long will the new language last (1 to 2, 3 to 6, or 7+ words)?

We train one causal backbone with two linear heads on the 15 language pairs of
[SwitchLingua](https://huggingface.co/datasets/Shelton1013/SwitchLingua_text) and compare an encoder made causal
(Model A, XLM-R base with a causal mask) with a natively causal decoder (Model B, Qwen2.5-0.5B).
The main metric is the anticipatory F1 of the switch class with a threshold tuned per pair on dev, and
sigma, the spread of F1 across the 15 pairs (lower = more universal).

## Main results

Test split, mean over the 15 pairs, mean ± standard deviation over three seeds (42, 1, 2).

| Model | F1 | sigma across pairs | duration accuracy | F1 intra-sentential |
|---|---|---|---|---|
| Naive baseline (P(switch \| current word)) | 0.644 | 0.068 | 0.617 | n/a |
| A: XLM-R base + causal mask (277.5M) | 0.784 ± 0.001 | 0.070 | 0.694 ± 0.001 | 0.680 |
| B: Qwen2.5-0.5B (494M) | **0.807 ± 0.001** | **0.063** | **0.704 ± 0.000** | **0.712** |

* Model B is ahead on all 15 pairs with every seed; Model A reaches 97 percent of its F1 with 56 percent of the
  parameters and a sixth of the training time.
* The causal mask has to be used in training: XLM-R trained with full attention and tested with the mask scores
  0.582 ± 0.032, below the baseline (with full attention at test time it scores 0.973 by reading the next word).
* Stripping punctuation costs Model A 0.112 F1 (0.784 to 0.671), most on the pairs whose switches usually follow
  punctuation. The four weakest pairs (Filipino, Cantonese, Malay, Hindi) are weak because most of their switches
  are short insertions that no punctuation announces.

Details: [`final/README.md`](final/README.md).

## Repository layout

| Folder | Stage | What it contains |
|---|---|---|
| [`update1/`](update1/README.md) | Update 1 (week 6) | Word-level language tagging for all 15 pairs, switch and duration labels, 80/10/10 split, streaming DataLoader, causal leak test, naive baselines |
| [`update2/`](update2/README.md) | Update 2 (week 11) | Dual-head model, weighted multitask loss with `ignore_index = -1`, training and evaluation, the two-backbone experiment, loss-weighting sweep, attention-mask ablation, Kaggle scripts |
| [`final/`](final/README.md) | Final (week 14) | Repeated runs with three seeds, error analysis, punctuation ablation, aggregation scripts and the streaming demo |

Each folder has its own README with the commands and a `results/` folder with the tables and figures
used in the report.

## Setup

Python 3.10 or newer.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r update1/requirements.txt -r update2/requirements.txt
```

The dataset is gated on Hugging Face and licensed for non-commercial use (CC BY-NC), so it is **not** in this repository.
Accept the terms on the dataset page, log in once with `hf auth login`, then build the processed data:

```bash
cd update1 && python split.py && cd ..
```

This writes `update1/data_processed/<pair>/{train,dev,test}.jsonl` (about 200 MB), which every later stage reads.

## Reproducing the results

Training needs a GPU. We used free Kaggle T4 GPUs (`update2/kaggle/`), one RTX 5070 Ti laptop GPU and a V100 on
the Northeastern Explorer cluster; the same configuration gave the same F1 within 0.002 on all three.

```bash
cd update2
pytest -q tests                                                                   # unit tests, tiny models, CPU
python train.py --model xlmr --epochs 2 --batch_size 32 --seed 42                 # Model A
python train.py --model qwen --epochs 2 --batch_size 4 --grad_accum 8 --data_parallel 0 --seed 42   # Model B
python train.py --model xlmr --epochs 2 --batch_size 32 --attention bidirectional # trained without the mask
python train.py --model xlmr --epochs 2 --batch_size 32 --strip_punct 1           # punctuation ablation
python evaluate.py --run_dir runs/<run> --save_predictions 1                      # word-level test predictions
python evaluate.py --run_dir runs/<run> --attention causal                        # test under another mask
cd ../final
python aggregate.py --group "Model A=<run>,<run>,<run>" --group "Model B=<run>,<run>,<run>"
python error_analysis.py --pred "Model B=<run>/test_predictions.csv.gz"
python demo.py --run_dir <run> --pair Spanish_eng --text "Cuando termine mi maestría, I will invest in sustainable projects."
```

Model checkpoints (0.5 to 1 GB) are not in the repository.
