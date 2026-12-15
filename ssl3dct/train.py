"""A step-based PyTorch training loop shared by pretraining and fine-tuning.

What it handles:
- mixed precision (AMP): fp16 maths on the GPU, about 2x faster and half the memory
- learning rate: linear warmup, then cosine decay to zero
- gradient clipping
- checkpoints every N steps and automatic resume (Kaggle sessions can stop)
- Weights & Biases logging (only from the main process)
- multi-GPU with DistributedDataParallel when started with torchrun
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Callable

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler


# ---------------------------------------------------------------- distributed

def setup_distributed() -> tuple[torch.device, int, int]:
    """Start DDP if launched with torchrun, else use one device. Returns (device, rank, world_size).

    On GPUs DDP uses NCCL; on CPU it falls back to gloo, which is only useful for testing.
    """
    if "RANK" in os.environ:
        if torch.cuda.is_available():
            dist.init_process_group("nccl")
            local_rank = int(os.environ["LOCAL_RANK"])
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
        else:
            dist.init_process_group("gloo")
            device = torch.device("cpu")
        return device, dist.get_rank(), dist.get_world_size()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return device, 0, 1


def cleanup_distributed():
    if dist.is_initialized():
        dist.destroy_process_group()


def make_loader(dataset: Dataset, batch_size: int, world_size: int, rank: int,
                shuffle: bool = True, num_workers: int = 2) -> DataLoader:
    """With DDP each GPU gets a different part of the data through DistributedSampler."""
    sampler = DistributedSampler(dataset, world_size, rank, shuffle=shuffle) if world_size > 1 else None
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle and sampler is None,
                      sampler=sampler, num_workers=num_workers, pin_memory=torch.cuda.is_available(),
                      drop_last=shuffle, persistent_workers=num_workers > 0)


# ---------------------------------------------------------------- schedule

def warmup_cosine(step: int, total_steps: int, warmup_steps: int) -> float:
    """Learning-rate multiplier: 0 -> 1 linearly during warmup, then cosine down to 0."""
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))


# ---------------------------------------------------------------- logging

class Logger:
    """Sends metrics to Weights & Biases if available, and always prints them."""

    def __init__(self, enabled: bool, out_dir: Path, run_name: str, config: dict, project: str):
        self.run = None
        if not enabled:
            return
        try:
            import wandb
        except ImportError:
            print("wandb not installed: logging to the console only")
            return
        if os.environ.get("WANDB_MODE") != "disabled" and not os.environ.get("WANDB_API_KEY"):
            print("WANDB_API_KEY not set: logging to the console only")
            return
        id_file = out_dir / "wandb_id.txt"  # same W&B run after a resume
        run_id = id_file.read_text().strip() if id_file.exists() else wandb.util.generate_id()
        id_file.write_text(run_id)
        self.run = wandb.init(project=project, name=run_name, id=run_id, resume="allow",
                              config=config, dir=str(out_dir))

    def log(self, metrics: dict, step: int):
        if self.run is not None:
            self.run.log(metrics, step=step)

    def finish(self):
        if self.run is not None:
            self.run.finish()


# ---------------------------------------------------------------- trainer

class Trainer:
    """Runs `total_steps` optimisation steps of `loss_fn(model, batch) -> loss`.

    Step-based (not epoch-based), so runs on different amounts of data can be
    given the same compute budget.
    """

    def __init__(self, model: torch.nn.Module, loss_fn: Callable, out_dir: str | Path, *,
                 total_steps: int, lr: float, weight_decay: float = 0.05, warmup_steps: int = 0,
                 grad_clip: float = 1.0, amp: bool = True, ckpt_every: int = 500, log_every: int = 50,
                 device: torch.device | None = None, rank: int = 0, world_size: int = 1,
                 logger: Logger | None = None):
        self.device = device or torch.device("cpu")
        self.rank, self.world_size = rank, world_size
        self.is_main = rank == 0
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)

        model = model.to(self.device)
        if world_size > 1:
            model = DDP(model, device_ids=[self.device.index] if self.device.type == "cuda" else None)
        self.model = model
        self.loss_fn = loss_fn
        self.total_steps, self.grad_clip = total_steps, grad_clip
        self.ckpt_every, self.log_every = ckpt_every, log_every
        self.logger = logger or Logger(False, self.out_dir, "", {}, "")

        # No weight decay on biases, norms and tokens (standard for transformers).
        decay = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim > 1 and "token" not in n]
        no_decay = [p for n, p in model.named_parameters() if p.requires_grad and (p.ndim <= 1 or "token" in n)]
        self.optimizer = torch.optim.AdamW(
            [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
            lr=lr, betas=(0.9, 0.95))
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lambda s: warmup_cosine(s, total_steps, warmup_steps))

        self.amp = amp and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
        self.step = 0

    @property
    def raw_model(self) -> torch.nn.Module:
        return self.model.module if isinstance(self.model, DDP) else self.model

    # -- checkpoints

    def save(self, name: str = "last.pt"):
        if not self.is_main:
            return
        state = {"model": self.raw_model.state_dict(), "optimizer": self.optimizer.state_dict(),
                 "scheduler": self.scheduler.state_dict(), "scaler": self.scaler.state_dict(),
                 "step": self.step}
        tmp = self.out_dir / f"{name}.tmp"
        torch.save(state, tmp)
        tmp.replace(self.out_dir / name)  # never leave a half-written checkpoint

    def resume(self, name: str = "last.pt") -> bool:
        path = self.out_dir / name
        if not path.exists():
            return False
        state = torch.load(path, map_location=self.device, weights_only=False)
        self.raw_model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.scaler.load_state_dict(state["scaler"])
        self.step = state["step"]
        if self.is_main:
            print(f"Resumed from step {self.step}")
        return True

    # -- training

    def fit(self, loader: DataLoader, on_checkpoint: Callable | None = None):
        """Train until total_steps. `on_checkpoint(trainer)` runs after each checkpoint (e.g. validation)."""
        self.model.train()
        epoch = self.step // max(1, len(loader))
        running, t0 = 0.0, time.time()
        while self.step < self.total_steps:
            if isinstance(loader.sampler, DistributedSampler):
                loader.sampler.set_epoch(epoch)  # different shuffle each epoch on every GPU
            for batch in loader:
                if self.step >= self.total_steps:
                    break
                loss = self.train_step(batch)
                running += loss
                self.step += 1

                if self.step % self.log_every == 0 and self.is_main:
                    elapsed = time.time() - t0
                    metrics = {"train/loss": running / self.log_every,
                               "train/lr": self.scheduler.get_last_lr()[0],
                               "train/steps_per_sec": self.log_every / elapsed}
                    print(f"step {self.step}/{self.total_steps}  loss {metrics['train/loss']:.4f}  "
                          f"lr {metrics['train/lr']:.2e}  {metrics['train/steps_per_sec']:.2f} it/s")
                    self.logger.log(metrics, self.step)
                    running, t0 = 0.0, time.time()

                if self.step % self.ckpt_every == 0 or self.step == self.total_steps:
                    self.save()
                    if on_checkpoint is not None:
                        on_checkpoint(self)
                        self.model.train()
            epoch += 1

    def train_step(self, batch) -> float:
        batch = to_device(batch, self.device)
        with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.amp):
            loss = self.loss_fn(self.model, batch)
        self.optimizer.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        if self.grad_clip:
            self.scaler.unscale_(self.optimizer)  # clip the real gradients, not the scaled ones
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.scheduler.step()
        return loss.item()


def to_device(batch, device):
    if isinstance(batch, (list, tuple)):
        return type(batch)(to_device(b, device) for b in batch)
    return batch.to(device, non_blocking=True)


def save_json(obj: dict, path: str | Path):
    Path(path).write_text(json.dumps(obj, indent=2))
