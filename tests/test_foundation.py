"""The foundation model wrapper, tested with a fake checkpoint in the published format.

The real weights (411 MB) are downloaded on Kaggle; here a checkpoint with the same
key names but random values checks that loading and the forward pass work. Local
tests use a tiny Swin (feature size 12); the full-size end-to-end runs need a GPU.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("monai")

from ssl3dct import foundation  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
SMALL = 12  # tiny Swin for CPU tests; must be divisible by 3
needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="full-size Swin: run on a GPU (Kaggle)")


def fake_published_checkpoint(path, feature_size=SMALL):
    """Random weights under the key names of model_swinvit.pt ("module.layersN.0...")."""
    from monai.networks.nets import SwinUNETR

    swin = SwinUNETR(in_channels=1, out_channels=1, feature_size=feature_size).swinViT
    sd = {"module.patch_embed.proj.weight": torch.randn_like(swin.patch_embed.proj.weight),
          "module.patch_embed.proj.bias": torch.randn_like(swin.patch_embed.proj.bias)}
    for name in ("layers1", "layers2", "layers3", "layers4"):
        stage = getattr(swin, name)[0]
        for i, block in stage.blocks.named_children():
            for key, tensor in block.state_dict().items():
                key = key.replace("mlp.linear1", "mlp.fc1").replace("mlp.linear2", "mlp.fc2")
                sd[f"module.{name}.0.blocks.{i}.{key}"] = (
                    tensor.clone() if "index" in key else torch.randn_like(tensor.float()))
        for key in ("reduction.weight", "norm.weight", "norm.bias"):
            sd[f"module.{name}.0.downsample.{key}"] = torch.randn_like(stage.downsample.state_dict()[key])
    torch.save({"state_dict": sd}, path)
    return sd


def test_intensity_rescaling_matches_the_pretraining_window():
    x = torch.tensor([0.0, 1.0])            # our window: -1000 HU and 400 HU
    y = foundation.to_foundation_input(x)    # theirs: (HU + 1000) / 2000
    assert torch.allclose(y, torch.tensor([0.0, 0.7]))


def test_published_weights_are_loaded_into_the_encoder(tmp_path):
    sd = fake_published_checkpoint(tmp_path / "model_swinvit.pt")
    model = foundation.SwinClassifier(tmp_path / "model_swinvit.pt", feature_size=SMALL)
    assert torch.equal(model.swin.patch_embed.proj.weight, sd["module.patch_embed.proj.weight"])
    assert torch.equal(model.swin.layers4[0].blocks[1].mlp.linear2.weight,
                       sd["module.layers4.0.blocks.1.mlp.fc2.weight"])
    x = torch.rand(1, 1, 64, 64, 64)
    assert model.features(x).shape == (1, 16 * SMALL)   # 768 with the real feature size 48
    assert model(x).shape == (1,)


@needs_gpu
def test_linear_probe_accepts_the_foundation_model(fake_processed, tmp_path):
    fake_published_checkpoint(tmp_path / "model_swinvit.pt", foundation.FEATURE_SIZE)
    env = {**os.environ, "WANDB_MODE": "disabled"}
    cmd = [sys.executable, str(REPO / "scripts/linear_probe.py"), "--data", str(fake_processed),
           "--encoder", f"swin_fm=swin:{tmp_path / 'model_swinvit.pt'}", "--fractions", "1.0",
           "--out", str(tmp_path / "probe")]
    result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=900)
    assert result.returncode == 0, result.stderr[-3000:]
    assert "swin_fm" in (tmp_path / "probe" / "linear_probe_summary.csv").read_text()


@needs_gpu
def test_finetune_names_the_foundation_run(fake_processed, tmp_path):
    fake_published_checkpoint(tmp_path / "model_swinvit.pt", foundation.FEATURE_SIZE)
    env = {**os.environ, "WANDB_MODE": "disabled"}
    cmd = [sys.executable, str(REPO / "scripts/finetune.py"), "--data", str(fake_processed),
           "--init", f"swin:{tmp_path / 'model_swinvit.pt'}", "--out", str(tmp_path / "res"),
           "--steps", "2", "--eval-every", "2", "--batch-size", "4", "--warmup", "1",
           "--mc-samples", "2", "--num-workers", "0"]
    result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=900)
    assert result.returncode == 0, result.stderr[-3000:]
    [res] = (tmp_path / "res").glob("ft-swin-fm-*/results.json")
    assert json.loads(res.read_text())["init"] == "swin-fm"
