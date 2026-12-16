"""Evaluation: AUC with bootstrap confidence intervals, calibration and MC dropout."""

from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import roc_auc_score


def bootstrap_ci(y, p, metric=roc_auc_score, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0):
    """Point estimate and (1 - alpha) percentile interval by resampling the test cases.

    With ~100 test nodules a single AUC number is noisy; the interval shows how
    much it could move with a different sample of patients.
    """
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:  # AUC needs both classes
            continue
        stats.append(metric(y[idx], p[idx]))
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return float(metric(y, p)), float(lo), float(hi)


def expected_calibration_error(y, p, n_bins: int = 10) -> float:
    """Average gap between predicted probability and observed frequency, over 10 bins.

    0 means that, e.g., of the nodules given 70% malignancy, 70% really are malignant.
    """
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        in_bin = bins == b
        if in_bin.any():
            ece += in_bin.mean() * abs(p[in_bin].mean() - y[in_bin].mean())
    return float(ece)


def platt_calibrate(y_val, p_val, p_test):
    """Recalibrate test probabilities with Platt scaling fitted on the validation set.

    Training weights the rarer malignant class up, which on purpose pushes
    probabilities upwards. A logistic fit on the validation logits (a * logit + b)
    undoes that shift. It is monotonic, so AUC does not change; only ECE does.
    """
    from sklearn.linear_model import LogisticRegression

    def logit(p):
        p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))[:, None]

    platt = LogisticRegression(C=1e6, max_iter=1000).fit(logit(p_val), np.asarray(y_val))
    return platt.predict_proba(logit(p_test))[:, 1]


def summarize(y, p, seed: int = 0, y_val=None, p_val=None) -> dict:
    """AUC with bootstrap CI, ECE and accuracy. With validation predictions, also the
    ECE after Platt scaling (`ece_calibrated`)."""
    auc, lo, hi = bootstrap_ci(y, p, seed=seed)
    out = {"auc": auc, "auc_ci_low": lo, "auc_ci_high": hi,
           "ece": expected_calibration_error(y, p),
           "accuracy": float(((np.asarray(p) >= 0.5) == np.asarray(y)).mean()),
           "n": int(len(y)), "n_malignant": int(np.sum(y))}
    if p_val is not None:
        out["ece_calibrated"] = expected_calibration_error(y, platt_calibrate(y_val, p_val, p))
    return out


@torch.no_grad()
def predict(model, loader, device, mc_samples: int = 0):
    """Probabilities for every case. With mc_samples > 0, dropout stays on (MC dropout).

    MC dropout runs the same input many times with different dropout masks; the
    spread of the answers is an estimate of how unsure the model is.
    Returns (labels, mean probability, standard deviation or None).
    """
    model.eval()
    if mc_samples:
        for m in model.modules():
            if isinstance(m, torch.nn.Dropout):
                m.train()
    ys, means, stds = [], [], []
    for x, y in loader:
        x = x.to(device)
        runs = max(1, mc_samples)
        probs = torch.stack([torch.sigmoid(model(x).float()) for _ in range(runs)])
        ys.append(y.numpy())
        means.append(probs.mean(0).cpu().numpy())
        stds.append(probs.std(0).cpu().numpy() if mc_samples else np.zeros(len(y)))
    model.eval()
    y, mean, std = np.concatenate(ys), np.concatenate(means), np.concatenate(stds)
    return y, mean, (std if mc_samples else None)


def uncertainty_report(y, p, std, keep: float = 0.8) -> dict:
    """Is the uncertainty useful? Compare all cases with the most certain `keep` share.

    If MC dropout works, wrong predictions should have higher spread, and AUC on the
    80% most certain nodules should be higher than on all of them.
    """
    y, p, std = map(np.asarray, (y, p, std))
    wrong = (p >= 0.5) != y
    certain = std <= np.quantile(std, keep)
    report = {"std_correct": float(std[~wrong].mean()) if (~wrong).any() else None,
              "std_wrong": float(std[wrong].mean()) if wrong.any() else None,
              "auc_all": float(roc_auc_score(y, p))}
    if len(np.unique(y[certain])) == 2:
        report[f"auc_most_certain_{int(keep * 100)}pct"] = float(roc_auc_score(y[certain], p[certain]))
    return report
