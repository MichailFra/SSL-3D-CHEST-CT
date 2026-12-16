"""Linear probe: how good are frozen encoder features for malignancy, with few labels?

The encoder is not trained here. Each nodule patch is turned into one feature
vector once (cached), then a logistic regression is fitted on 10%, 25% and 100%
of the training labels. Because this takes seconds, every label fraction is
repeated with several random subsets of nodules.

    python scripts/linear_probe.py --data DATA \
        --encoder random=none --encoder mae75=checkpoints/mae-mask75/mae_final.pt \
        --encoder swin_fm=swin:model_swinvit.pt

`random=none` is a randomly initialised encoder: a baseline that shows how much
of the result comes from pretraining. `swin:` loads the public Swin UNETR
foundation model (ssl3dct/foundation.py) for comparison.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ssl3dct import metrics, models  # noqa: E402
from ssl3dct.data import NoduleDataset, stratified_subset  # noqa: E402
from ssl3dct.train import make_loader, save_json  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--data", required=True)
    p.add_argument("--encoder", action="append", required=True,
                   help="name=path to MAE weights, name=none for random init, name=swin:<path> for the foundation model")
    p.add_argument("--fractions", type=float, nargs="+", default=[0.1, 0.25, 1.0])
    p.add_argument("--seeds", type=int, default=5, help="random label subsets per fraction")
    p.add_argument("--out", default="results/linear_probe")
    p.add_argument("--tiny", action="store_true")
    return p.parse_args()


@torch.no_grad()
def extract(encoder, dataset, device) -> np.ndarray:
    encoder.eval()
    loader = make_loader(dataset, 32, 1, 0, shuffle=False, num_workers=0)
    return np.concatenate([encoder.features(x.to(device)).float().cpu().numpy() for x, _ in loader])


def fit_probe(x_train, y_train, x_val, y_val):
    """Logistic regression; the regularisation strength is chosen on the validation set."""
    scaler = StandardScaler().fit(x_train)
    best = None
    for c in (0.001, 0.01, 0.1, 1.0):
        clf = LogisticRegression(C=c, class_weight="balanced", max_iter=2000)
        clf.fit(scaler.transform(x_train), y_train)
        auc = roc_auc_score(y_val, clf.predict_proba(scaler.transform(x_val))[:, 1])
        if best is None or auc > best[0]:
            best = (auc, clf)
    return scaler, best[1], best[0]


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    splits = {s: NoduleDataset(args.data, s) for s in ("train", "val", "test")}
    train_table = splits["train"].table  # row i = training patch i

    rows = []
    for spec in args.encoder:
        name, path = spec.split("=", 1)
        torch.manual_seed(0)
        encoder = models.build_classifier("scratch" if path == "none" else path, tiny=args.tiny)
        encoder.to(device)
        feats = {s: extract(encoder, ds, device) for s, ds in splits.items()}
        labels = {s: ds.labels for s, ds in splits.items()}
        print(f"{name}: features {feats['train'].shape}")

        for fraction in args.fractions:
            for seed in range(args.seeds if fraction < 1 else 1):
                keep = stratified_subset(train_table, fraction, seed).index.to_numpy() if fraction < 1 \
                    else np.arange(len(train_table))
                scaler, clf, val_auc = fit_probe(feats["train"][keep], labels["train"][keep],
                                                 feats["val"], labels["val"])
                p = clf.predict_proba(scaler.transform(feats["test"]))[:, 1]
                p_val = clf.predict_proba(scaler.transform(feats["val"]))[:, 1]
                res = metrics.summarize(labels["test"], p, seed=seed, y_val=labels["val"], p_val=p_val)
                rows.append({"encoder": name, "label_fraction": fraction, "seed": seed,
                             "n_train": len(keep), "val_auc": val_auc, **res})
                print(f"  {int(fraction * 100):>3}% labels, seed {seed}: test AUC {res['auc']:.3f} "
                      f"[{res['auc_ci_low']:.3f}, {res['auc_ci_high']:.3f}]")

    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "linear_probe.csv", index=False)
    summary = table.groupby(["encoder", "label_fraction"]).agg(
        auc_mean=("auc", "mean"), auc_std=("auc", "std"), ece_calibrated=("ece_calibrated", "mean"),
        runs=("auc", "count")).reset_index()
    summary.to_csv(out_dir / "linear_probe_summary.csv", index=False)
    save_json({"encoders": args.encoder, "fractions": args.fractions, "seeds": args.seeds},
              out_dir / "config.json")
    print("\nMean test AUC over label subsets:")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
