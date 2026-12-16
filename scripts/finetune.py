"""Fine-tune the nodule classifier (benign vs malignant) from MAE weights or from scratch.

    python scripts/finetune.py --data DATA --init checkpoints/mae-mask75/mae_final.pt --label-fraction 0.1
    python scripts/finetune.py --data DATA --init scratch --label-fraction 0.1
    python scripts/finetune.py --data DATA --init swin:model_swinvit.pt --label-fraction 0.1

The whole network is trained. The checkpoint with the best validation AUC is kept
and evaluated once on the test set: AUC with a bootstrap 95% CI, calibration (ECE)
and MC dropout uncertainty. Results go to <out>/<run>/results.json.
Small enough for one GPU; two runs can share a 2-GPU machine with CUDA_VISIBLE_DEVICES.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ssl3dct import metrics, models  # noqa: E402
from ssl3dct.data import NoduleDataset  # noqa: E402
from ssl3dct.train import Logger, Trainer, make_loader, save_json  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--data", required=True)
    p.add_argument("--init", required=True,
                   help="'scratch', path to MAE weights, or 'swin:<path>' for the Swin UNETR foundation model")
    p.add_argument("--name", help="run name (default: from --init)")
    p.add_argument("--label-fraction", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0, help="which labelled subset and model init")
    p.add_argument("--out", default="results")
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--mc-samples", type=int, default=30)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--wandb-project", default="ssl-3d-chest-ct")
    p.add_argument("--tiny", action="store_true", help="tiny model, for quick tests on CPU")
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.name:
        init_name = args.name
    elif args.init == "scratch" or args.init.startswith("swin:"):
        init_name = "scratch" if args.init == "scratch" else "swin-fm"
    else:
        init_name = Path(args.init).parent.name
    run_name = f"ft-{init_name}-labels{int(args.label_fraction * 100)}-seed{args.seed}"
    out_dir = Path(args.out) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    model = models.build_classifier(args.init, tiny=args.tiny)

    train_set = NoduleDataset(args.data, "train", args.label_fraction, augment_data=True, seed=args.seed)
    val_set = NoduleDataset(args.data, "val")
    test_set = NoduleDataset(args.data, "test")
    loader = make_loader(train_set, min(args.batch_size, len(train_set)), 1, 0, num_workers=args.num_workers)
    val_loader = make_loader(val_set, 32, 1, 0, shuffle=False, num_workers=0)
    test_loader = make_loader(test_set, 32, 1, 0, shuffle=False, num_workers=0)

    # Fewer malignant than benign nodules: weight the malignant ones up in the loss.
    n_pos = train_set.labels.sum()
    pos_weight = torch.tensor((len(train_set) - n_pos) / max(n_pos, 1), device=device)

    def loss_fn(net, batch):
        x, y = batch
        return torch.nn.functional.binary_cross_entropy_with_logits(net(x).float(), y, pos_weight=pos_weight)

    config = {**vars(args), "n_train": len(train_set), "n_val": len(val_set), "n_test": len(test_set)}
    save_json(config, out_dir / "config.json")
    print(f"{run_name}: {len(train_set)} train / {len(val_set)} val / {len(test_set)} test nodules")
    logger = Logger(True, out_dir, run_name, config, args.wandb_project)

    trainer = Trainer(model, loss_fn, out_dir, total_steps=args.steps, lr=args.lr, warmup_steps=args.warmup,
                      ckpt_every=args.eval_every, log_every=args.eval_every, device=device, logger=logger)
    trainer.resume()

    best = {"auc": -1.0}
    best_file = out_dir / "best_val.json"
    if best_file.exists():
        import json
        best = json.loads(best_file.read_text())

    def validate(t: Trainer):
        """Keep the weights with the best validation AUC (the test set is not looked at)."""
        y, p, _ = metrics.predict(t.raw_model, val_loader, t.device)
        auc = metrics.roc_auc_score(y, p) if len(np.unique(y)) == 2 else float("nan")
        print(f"  val AUC {auc:.3f}")
        t.logger.log({"val/auc": auc}, t.step)
        if auc > best["auc"]:
            best.update(auc=float(auc), step=t.step)
            torch.save(t.raw_model.state_dict(), out_dir / "best.pt")
            save_json(best, best_file)

    trainer.fit(loader, on_checkpoint=validate)

    # Final evaluation on the test set, once, with the best validation weights.
    model.load_state_dict(torch.load(out_dir / "best.pt", map_location=device))
    y, p, _ = metrics.predict(model, test_loader, device)
    y_val, p_val, _ = metrics.predict(model, val_loader, device)  # for Platt calibration of the ECE
    y_mc, p_mc, std = metrics.predict(model, test_loader, device, mc_samples=args.mc_samples)
    results = {"run": run_name, "init": init_name, "label_fraction": args.label_fraction, "seed": args.seed,
               "best_val_auc": best["auc"], "best_step": best.get("step"),
               "test": metrics.summarize(y, p, seed=args.seed, y_val=y_val, p_val=p_val),
               "test_mc_dropout": {**metrics.summarize(y_mc, p_mc, seed=args.seed),
                                   **metrics.uncertainty_report(y_mc, p_mc, std)}}
    save_json(results, out_dir / "results.json")
    t = results["test"]
    print(f"TEST AUC {t['auc']:.3f} [{t['auc_ci_low']:.3f}, {t['auc_ci_high']:.3f}]  "
          f"ECE {t['ece']:.3f} (calibrated {t['ece_calibrated']:.3f})")
    logger.log({f"test/{k}": v for k, v in t.items() if isinstance(v, float)}, trainer.step)
    logger.finish()


if __name__ == "__main__":
    main()
