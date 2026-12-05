"""End-to-end smoke test: a tiny random backbone, two pairs, a handful of steps on the CPU."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

pytest.importorskip("torch")
pytest.importorskip("transformers")

import setup_path  # noqa: E402, F401
from data import DEFAULT_DATA_DIR  # noqa: E402

pytestmark = pytest.mark.skipif(not (DEFAULT_DATA_DIR / "Spanish_eng" / "train.jsonl").exists(),
                                reason="run update1/split.py first")


@pytest.mark.parametrize("model", ["xlmr", "qwen"])
def test_train_evaluate_roundtrip(tmp_path, model):
    import train
    import evaluate

    try:
        summary = train.main([
            "--tiny", "--model", model, "--pairs", "Spanish_eng", "Hindi_eng",
            "--max_train_convs", "20", "--max_dev_convs", "10", "--max_test_convs", "10",
            "--epochs", "1", "--max_steps", "4", "--batch_size", "4", "--eval_every", "2", "--log_every", "1",
            "--device", "cpu", "--out_dir", str(tmp_path), "--run_name", "smoke",
        ])
    except OSError as e:  # tokenizer not cached and offline
        pytest.skip(f"tokenizer not available: {e}")
    for name in ("config.json", "train.log", "train_log.csv", "dev_log.csv", "dev_metrics.csv", "test_metrics.csv",
                 "summary.json", "results.md", "model.pt"):
        assert (tmp_path / name).exists(), name
    assert summary["steps"] == 4
    assert summary["test"]["pairs"] == 2
    assert 0 <= summary["test"]["mean_F1"] <= 1
    assert all(v == v for v in summary["test_losses"].values())  # no NaN
    log_lines = (tmp_path / "train_log.csv").read_text().strip().splitlines()
    assert len(log_lines) == 1 + 4  # header + one row per step (log_every 1)
    config = json.loads((tmp_path / "config.json").read_text())
    assert config["tiny"] is True

    res = evaluate.main(["--run_dir", str(tmp_path), "--split", "test", "--max_convs", "5", "--device", "cpu",
                         "--streaming_check", "2"])
    assert res["streaming_max_abs_diff"] < 1e-3


def test_bidirectional_run_evaluated_with_the_causal_mask(tmp_path):
    import train
    import evaluate

    try:
        summary = train.main([
            "--tiny", "--model", "xlmr", "--attention", "bidirectional", "--pairs", "Spanish_eng", "Hindi_eng",
            "--max_train_convs", "20", "--max_dev_convs", "10", "--max_test_convs", "10",
            "--epochs", "1", "--max_steps", "4", "--batch_size", "4", "--eval_every", "2", "--log_every", "1",
            "--device", "cpu", "--out_dir", str(tmp_path), "--run_name", "smoke_bidir",
        ])
    except OSError as e:
        pytest.skip(f"tokenizer not available: {e}")
    assert summary["attention"] == "bidirectional"
    res = evaluate.main(["--run_dir", str(tmp_path), "--attention", "causal", "--max_convs", "10", "--device", "cpu"])
    assert (tmp_path / "test_metrics_eval_causal.csv").exists()
    saved = json.loads((tmp_path / "eval_causal.json").read_text())
    assert saved["trained_attention"] == "bidirectional" and saved["eval_attention"] == "causal"
    assert 0 <= res["summary"]["mean_F1"] <= 1


def test_punctuation_ablation_and_saved_predictions(tmp_path):
    """--strip_punct reaches training and evaluation; --save_predictions writes one row per scored word."""
    import csv
    import gzip

    import train
    import evaluate
    from data import load_convs

    try:
        train.main([
            "--tiny", "--model", "xlmr", "--strip_punct", "1", "--pairs", "Spanish_eng", "Hindi_eng",
            "--max_train_convs", "20", "--max_dev_convs", "10", "--max_test_convs", "10",
            "--epochs", "1", "--max_steps", "2", "--batch_size", "4", "--eval_every", "2", "--log_every", "1",
            "--device", "cpu", "--out_dir", str(tmp_path), "--run_name", "smoke_nopunct",
        ])
    except OSError as e:
        pytest.skip(f"tokenizer not available: {e}")
    assert json.loads((tmp_path / "config.json").read_text())["strip_punct"] == 1
    assert "punctuation ablation" in (tmp_path / "train.log").read_text()
    evaluate.main(["--run_dir", str(tmp_path), "--split", "test", "--max_convs", "5", "--device", "cpu",
                   "--pairs", "Spanish_eng", "Hindi_eng", "--save_predictions", "1"])
    with gzip.open(tmp_path / "test_predictions.csv.gz", "rt", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    convs = load_convs(DEFAULT_DATA_DIR, "test", ["Spanish_eng", "Hindi_eng"], 5)
    assert len(rows) == sum(sum(1 for y in c["y_sw"] if y >= 0) for c in convs)
    by_id = {c["conv_id"]: c for c in convs}
    assert all(by_id[r["conv_id"]]["y_sw"][int(r["word_idx"])] == int(r["y_sw"]) for r in rows)
