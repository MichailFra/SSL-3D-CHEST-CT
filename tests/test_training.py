import os
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("monai")

from ssl3dct import models  # noqa: E402
from ssl3dct.data import CropDataset, NoduleDataset  # noqa: E402
from ssl3dct.train import Trainer, make_loader, warmup_cosine  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
TINY = dict(hidden_size=48, mlp_dim=96, num_layers=2, num_heads=4, decoder_hidden_size=36,
            decoder_mlp_dim=64, decoder_num_layers=1, decoder_num_heads=4)


def test_patchify_round_trip():
    x = torch.rand(2, 1, 64, 64, 64)
    assert torch.equal(models.unpatchify(models.patchify(x, 8), 8, 64), x)


def test_patchify_uses_the_same_token_order_as_the_patch_embedding():
    # A stride-8 convolution with all-ones weights sums each 8^3 cube, token by token.
    conv = torch.nn.Conv3d(1, 1, kernel_size=8, stride=8, bias=False)
    torch.nn.init.ones_(conv.weight)
    x = torch.rand(1, 1, 64, 64, 64)
    conv_tokens = conv(x).flatten(2).transpose(1, 2)[0, :, 0]
    assert torch.allclose(conv_tokens, models.patchify(x, 8)[0].sum(-1), atol=1e-3)


def test_mae_loss_counts_only_masked_tokens():
    x = torch.rand(1, 1, 64, 64, 64)
    target = models.patchify(x, 8)
    perfect = (target - target.mean(-1, keepdim=True)) / (target.var(-1, keepdim=True) + 1e-6).sqrt()
    mask = torch.zeros(1, 512, dtype=torch.int)
    mask[0, :384] = 1
    assert models.mae_loss(perfect, x, mask, 8) < 1e-6
    wrong_where_visible = perfect.clone()
    wrong_where_visible[0, 384:] += 5.0      # errors on visible tokens must not count
    assert models.mae_loss(wrong_where_visible, x, mask, 8) < 1e-6


def test_warmup_then_cosine():
    assert warmup_cosine(0, 100, 10) == pytest.approx(0.1)
    assert warmup_cosine(9, 100, 10) == pytest.approx(1.0)
    assert warmup_cosine(55, 100, 10) == pytest.approx(0.5)
    assert warmup_cosine(100, 100, 10) == pytest.approx(0.0)


def test_mae_output_shapes():
    mae = models.build_mae(0.75, **TINY)
    pred, mask = mae(torch.rand(2, 1, 64, 64, 64))
    assert pred.shape == (2, 512, 512)
    assert mask.sum(1).tolist() == [384, 384]   # 75% of 512 tokens hidden


def test_every_trainable_parameter_gets_a_gradient():
    # DDP stops with an error if a trainable parameter is never used.
    mae = models.build_mae(0.75, **TINY)
    x = torch.rand(2, 1, 64, 64, 64)
    pred, mask = mae(x)
    models.mae_loss(pred, x, mask, 8).backward()
    assert [n for n, p in mae.named_parameters() if p.requires_grad and p.grad is None] == []


def test_classifier_reuses_the_mae_encoder():
    mae = models.build_mae(0.75, **TINY)
    clf = models.NoduleClassifier(mae)
    assert clf.blocks is mae.blocks
    assert clf(torch.rand(3, 1, 64, 64, 64)).shape == (3,)


def test_datasets_read_the_prepared_folder(fake_processed):
    crops = CropDataset(fake_processed, splits=("train",))
    assert len(crops) == 6 * 4 and crops[0].shape == (1, 64, 64, 64)
    assert 0.0 <= crops[0].min() and crops[0].max() <= 1.0
    full = NoduleDataset(fake_processed, "train")
    tenth = NoduleDataset(fake_processed, "train", label_fraction=0.25)
    assert len(full) == 24 and len(tenth) == 6
    assert sorted(set(tenth.labels.tolist())) == [0.0, 1.0]   # both classes kept


def test_trainer_resumes_where_it_stopped(fake_processed, tmp_path):
    torch.manual_seed(0)
    mae = models.build_mae(0.75, **TINY)
    loader = make_loader(CropDataset(fake_processed), batch_size=4, world_size=1, rank=0, num_workers=0)

    def loss_fn(net, x):
        pred, mask = net(x)
        return models.mae_loss(pred, x, mask, 8)

    first = Trainer(mae, loss_fn, tmp_path / "run", total_steps=4, lr=1e-3, ckpt_every=2, log_every=2)
    first.fit(loader)
    assert first.step == 4

    second = Trainer(models.build_mae(0.75, **TINY), loss_fn, tmp_path / "run", total_steps=6, lr=1e-3,
                     ckpt_every=2, log_every=2)
    assert second.resume()
    assert second.step == 4
    for a, b in zip(first.raw_model.parameters(), second.raw_model.parameters()):
        assert torch.equal(a, b)
    second.fit(loader)
    assert second.step == 6


def test_pretrain_script_runs_end_to_end(fake_processed, tmp_path):
    env = {**os.environ, "WANDB_MODE": "disabled"}
    cmd = [sys.executable, str(REPO / "scripts" / "pretrain_mae.py"), "--data", str(fake_processed),
           "--out", str(tmp_path / "ckpt"), "--steps", "4", "--ckpt-every", "2", "--batch-size", "4",
           "--num-workers", "0", "--warmup", "1", "--tiny"]
    result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stderr[-2000:]
    run = tmp_path / "ckpt" / "mae-mask75"
    assert (run / "mae_final.pt").exists()
    assert (run / "reconstruction.png").exists()
