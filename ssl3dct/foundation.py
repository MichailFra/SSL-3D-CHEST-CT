"""A public 3D CT foundation model to compare against: the Swin UNETR encoder.

Tang et al., "Self-Supervised Pre-Training of Swin Transformers for 3D Medical
Image Analysis" (CVPR 2022) pretrained a Swin transformer on about 5,000 CT
scans with self-supervised tasks. MONAI publishes the weights. Here only the
encoder (`swinViT`) is used, with a small head on top, exactly like our own
NoduleClassifier, so the two can be compared under the same evaluation.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from . import preprocess as pp

WEIGHTS_URL = "https://github.com/Project-MONAI/MONAI-extra-test-data/releases/download/0.8.1/model_swinvit.pt"
FEATURE_SIZE = 48  # the size the published weights were trained with

# The weights were pretrained on CT scaled from [-1000, 1000] HU to [0, 1].
# Our patches are [-1000, 400] HU scaled to [0, 1], so they are rescaled to match.
FM_HU_MIN, FM_HU_MAX = -1000.0, 1000.0
_SCALE = (pp.HU_MAX - pp.HU_MIN) / (FM_HU_MAX - FM_HU_MIN)
_SHIFT = (pp.HU_MIN - FM_HU_MIN) / (FM_HU_MAX - FM_HU_MIN)


def to_foundation_input(x: torch.Tensor) -> torch.Tensor:
    """Our [0, 1] lung-window patch -> the intensity scale the foundation model expects."""
    return x * _SCALE + _SHIFT


def load_weights(path: str | Path) -> dict:
    """Load the published checkpoint without running any code stored in it (weights_only)."""
    try:
        weights = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"Could not load {path} safely as plain tensors: {e}") from e
    if "state_dict" not in weights:
        raise RuntimeError(f"{path} has no 'state_dict'; is it the Swin UNETR SSL checkpoint?")
    return weights


class SwinClassifier(nn.Module):
    """Pretrained Swin encoder + the same small head as NoduleClassifier.

    The input must be a multiple of 32 voxels per side; 64^3 gives a final
    2x2x2 grid of 768-dimensional features, averaged into one vector.
    """

    def __init__(self, weights_path: str | Path | None = None, head_dropout: float = 0.3,
                 feature_size: int = FEATURE_SIZE):
        super().__init__()
        from monai.networks.nets import SwinUNETR

        net = SwinUNETR(in_channels=1, out_channels=1, feature_size=feature_size)
        if weights_path is not None:
            net.load_from(load_weights(weights_path))
        self.swin = net.swinViT  # keep only the encoder; the segmentation decoder is not needed
        hidden = 16 * feature_size
        self.head = nn.Sequential(nn.Dropout(head_dropout), nn.Linear(hidden, 1))

    def features(self, x: torch.Tensor) -> torch.Tensor:
        deepest = self.swin(to_foundation_input(x), normalize=True)[-1]  # (B, 768, 2, 2, 2)
        return deepest.mean(dim=(2, 3, 4))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x)).squeeze(-1)
