import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from ssl3dct import metrics

REPO = Path(__file__).resolve().parents[1]


def test_bootstrap_interval_contains_the_estimate():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    p = np.clip(y * 0.6 + rng.normal(0.2, 0.25, 200), 0, 1)
    auc, lo, hi = metrics.bootstrap_ci(y, p, n_boot=500)
    assert lo <= auc <= hi
    assert 0.5 < lo and hi <= 1.0


def test_ece_is_zero_when_calibrated_and_large_when_overconfident():
    y = np.array([0] * 70 + [1] * 30)
    assert metrics.expected_calibration_error(y, np.full(100, 0.3)) == pytest.approx(0.0)
    assert metrics.expected_calibration_error(y, np.full(100, 0.99)) == pytest.approx(0.69)


def test_platt_scaling_fixes_shifted_probabilities_without_changing_auc():
    rng = np.random.default_rng(0)
    def sample(n):
        y = rng.integers(0, 2, n)
        logit = 2.0 * (y - 0.5) + rng.normal(0, 1, n)
        return y, 1 / (1 + np.exp(-(logit + 2.0)))      # +2: pushed up, like class weighting
    y_val, p_val = sample(400)
    y, p = sample(400)
    calibrated = metrics.platt_calibrate(y_val, p_val, p)
    assert metrics.expected_calibration_error(y, calibrated) < metrics.expected_calibration_error(y, p) / 2
    assert metrics.roc_auc_score(y, calibrated) == pytest.approx(metrics.roc_auc_score(y, p))
    res = metrics.summarize(y, p, y_val=y_val, p_val=p_val)
    assert res["ece_calibrated"] < res["ece"]


def test_uncertainty_report_keys():
    y = np.array([0, 0, 1, 1, 0, 1, 0, 1, 0, 1])
    p = np.array([.1, .2, .9, .8, .6, .4, .3, .7, .2, .9])
    std = np.array([.01, .02, .01, .02, .2, .2, .03, .02, .01, .01])
    rep = metrics.uncertainty_report(y, p, std)
    assert rep["std_wrong"] > rep["std_correct"]   # the two mistakes are the uncertain ones
    assert rep["auc_most_certain_80pct"] >= rep["auc_all"]


def _run(args, tmp_path):
    env = {**os.environ, "WANDB_MODE": "disabled"}
    result = subprocess.run([sys.executable, *map(str, args)], env=env, capture_output=True, text=True,
                            timeout=900, cwd=tmp_path)
    assert result.returncode == 0, result.stderr[-3000:]
    return result.stdout


@pytest.mark.parametrize("init", ["scratch", "mae"])
def test_finetune_script_end_to_end(fake_processed, tmp_path, init):
    pytest.importorskip("monai")
    if init == "mae":
        _run([REPO / "scripts/pretrain_mae.py", "--data", fake_processed, "--out", tmp_path / "ckpt",
              "--steps", "2", "--ckpt-every", "2", "--batch-size", "4", "--num-workers", "0",
              "--warmup", "1", "--tiny"], tmp_path)
        init = tmp_path / "ckpt" / "mae-mask75" / "mae_final.pt"
    _run([REPO / "scripts/finetune.py", "--data", fake_processed, "--init", init, "--out", tmp_path / "res",
          "--label-fraction", "0.5", "--steps", "4", "--eval-every", "2", "--batch-size", "4",
          "--warmup", "1", "--mc-samples", "3", "--num-workers", "0", "--tiny"], tmp_path)
    [results_file] = (tmp_path / "res").glob("*/results.json")
    res = json.loads(results_file.read_text())
    assert 0.0 <= res["test"]["auc"] <= 1.0
    assert "std_wrong" in res["test_mc_dropout"] or "std_correct" in res["test_mc_dropout"]


def test_linear_probe_script_end_to_end(fake_processed, tmp_path):
    pytest.importorskip("monai")
    out = _run([REPO / "scripts/linear_probe.py", "--data", fake_processed, "--encoder", "random=none",
                "--fractions", "0.5", "1.0", "--seeds", "2", "--out", tmp_path / "probe", "--tiny"], tmp_path)
    assert "Mean test AUC" in out
    summary = (tmp_path / "probe" / "linear_probe_summary.csv").read_text()
    assert summary.count("random") == 2
