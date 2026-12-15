"""Self-supervised pretraining of a 3D masked autoencoder on unlabelled CT crops.

One GPU:
    python scripts/pretrain_mae.py --data /kaggle/input/lidc-patches --mask-ratio 0.75
Two GPUs (DDP):
    torchrun --nproc_per_node 2 scripts/pretrain_mae.py --data ... --mask-ratio 0.75

Restarting the same command continues from the last checkpoint.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ssl3dct import models  # noqa: E402
from ssl3dct.data import CropDataset  # noqa: E402
from ssl3dct.train import (Logger, Trainer, cleanup_distributed, make_loader,  # noqa: E402
                           save_json, setup_distributed)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--data", required=True, help="folder made by prepare_data.py")
    p.add_argument("--out", default="checkpoints")
    p.add_argument("--mask-ratio", type=float, default=0.75)
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--batch-size", type=int, default=32, help="per GPU")
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--ckpt-every", type=int, default=500)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--wandb-project", default="ssl-3d-chest-ct")
    p.add_argument("--tiny", action="store_true", help="tiny model, for quick tests on CPU")
    return p.parse_args()


def main():
    args = parse_args()
    device, rank, world = setup_distributed()
    torch.manual_seed(rank)
    run_name = f"mae-mask{int(args.mask_ratio * 100)}"
    out_dir = Path(args.out) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    overrides = dict(hidden_size=48, mlp_dim=96, num_layers=2, num_heads=4, decoder_hidden_size=36,
                     decoder_mlp_dim=64, decoder_num_layers=1, decoder_num_heads=4) if args.tiny else {}
    model = models.build_mae(args.mask_ratio, **overrides)
    p = model.patch_size[0]

    def loss_fn(net, x):
        pred, mask = net(x)
        return models.mae_loss(pred, x, mask, p)

    train_set = CropDataset(args.data, splits=("train",))
    val_set = CropDataset(args.data, splits=("val",), augment_data=False)
    loader = make_loader(train_set, args.batch_size, world, rank, num_workers=args.num_workers)

    config = {**vars(args), "world_size": world, "n_train_crops": len(train_set),
              "params_M": sum(q.numel() for q in model.parameters()) / 1e6}
    logger = Logger(rank == 0, out_dir, run_name, config, args.wandb_project) if rank == 0 else None
    if rank == 0:
        save_json(config, out_dir / "config.json")
        print(f"{len(train_set)} training crops, {config['params_M']:.1f}M parameters, {world} process(es)")

    trainer = Trainer(model, loss_fn, out_dir, total_steps=args.steps, lr=args.lr,
                      warmup_steps=args.warmup, ckpt_every=args.ckpt_every, log_every=args.log_every, device=device,
                      rank=rank, world_size=world, logger=logger)
    trainer.resume()

    val_batch = torch.stack([val_set[i] for i in range(min(8, len(val_set)))])

    @torch.no_grad()
    def validate(t: Trainer):
        """Reconstruction loss on fixed validation crops, and a picture of the reconstruction."""
        if not t.is_main:
            return
        net = t.raw_model.eval()
        x = val_batch.to(t.device)
        rng_state = torch.get_rng_state()
        torch.manual_seed(0)  # same mask every time, so the numbers are comparable
        pred, mask = net(x)
        torch.set_rng_state(rng_state)  # training masks stay random
        loss = models.mae_loss(pred, x, mask, p).item()
        print(f"  val reconstruction loss {loss:.4f}")
        t.logger.log({"val/loss": loss}, t.step)
        save_reconstruction(x[0], pred[0], mask[0], p, out_dir / "reconstruction.png", t)

    trainer.fit(loader, on_checkpoint=validate)
    if rank == 0:
        torch.save(trainer.raw_model.state_dict(), out_dir / "mae_final.pt")
        logger.finish()
    cleanup_distributed()


def save_reconstruction(x, pred, mask, p, path, trainer):
    """Middle slice of: original, what the encoder saw, and the reconstruction."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    target = models.patchify(x[None], p)[0]
    mean, std = target.mean(-1, keepdim=True), (target.var(-1, keepdim=True) + 1e-6).sqrt()
    recon = pred.float() * std + mean  # undo the per-token normalisation
    m = mask[:, None].float()
    visible = models.unpatchify((target * (1 - m))[None], p, x.shape[-1])[0, 0]
    filled = models.unpatchify((target * (1 - m) + recon * m)[None], p, x.shape[-1])[0, 0]

    mid = x.shape[-1] // 2
    images = [x[0, :, :, mid], visible[:, :, mid], filled[:, :, mid]]
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.2))
    for ax, im, title in zip(axes, images, ["original", "visible to encoder", "reconstruction"]):
        ax.imshow(np.clip(im.cpu().numpy(), 0, 1), cmap="gray", vmin=0, vmax=1)
        ax.set_title(title)
        ax.axis("off")
    fig.suptitle(f"step {trainer.step}")
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)
    if trainer.logger.run is not None:
        import wandb
        trainer.logger.log({"val/reconstruction": wandb.Image(str(path))}, trainer.step)


if __name__ == "__main__":
    main()
