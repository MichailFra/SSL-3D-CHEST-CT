"""3D masked autoencoder (MONAI) and a nodule classifier that reuses its encoder."""

from __future__ import annotations

import torch
from torch import nn

# A small ViT that fits on a 16 GB T4 with 64^3 inputs: 8^3 voxel tokens -> 512 tokens.
# Hidden sizes must be divisible by 6 (3D sin-cos position embedding) and by the head count.
ENCODER = dict(img_size=64, patch_size=8, hidden_size=384, mlp_dim=1536, num_layers=8, num_heads=6)
DECODER = dict(decoder_hidden_size=192, decoder_mlp_dim=768, decoder_num_layers=2, decoder_num_heads=6)
# Very small version, only for quick tests on CPU.
TINY = dict(hidden_size=48, mlp_dim=96, num_layers=2, num_heads=4, decoder_hidden_size=36,
            decoder_mlp_dim=64, decoder_num_layers=1, decoder_num_heads=4)


def build_mae(mask_ratio: float = 0.75, **overrides):
    from monai.networks.nets import MaskedAutoEncoderViT

    cfg = {**ENCODER, **DECODER, **overrides}
    mae = MaskedAutoEncoderViT(in_channels=1, masking_ratio=mask_ratio, spatial_dims=3, **cfg)
    # MONAI creates a cross-attention LayerNorm in every transformer block even when
    # cross-attention is off. It is never used, and DDP fails on parameters that get
    # no gradient, so it is frozen.
    for name, param in mae.named_parameters():
        if "norm_cross_attn" in name:
            param.requires_grad_(False)
    return mae


def load_mae(path=None, tiny: bool = False):
    """A MAE with pretrained weights from `path`, or randomly initialised if path is None.

    Accepts both the final weights (mae_final.pt) and a training checkpoint (last.pt).
    """
    mae = build_mae(**(TINY if tiny else {}))
    if path is not None:
        state = torch.load(path, map_location="cpu", weights_only=False)
        mae.load_state_dict(state["model"] if "model" in state else state)
    return mae


def patchify(x: torch.Tensor, p: int) -> torch.Tensor:
    """(B, 1, D, H, W) -> (B, N, p^3), tokens in the same order as MONAI's patch embedding.

    The patch embedding is a stride-p convolution followed by flatten, so token n
    is the n-th cube in row-major (depth, height, width) order.
    """
    b, c, d, h, w = x.shape
    x = x.reshape(b, c, d // p, p, h // p, p, w // p, p)
    x = x.permute(0, 2, 4, 6, 3, 5, 7, 1)
    return x.reshape(b, (d // p) * (h // p) * (w // p), p ** 3 * c)


def unpatchify(tokens: torch.Tensor, p: int, size: int) -> torch.Tensor:
    """Inverse of patchify for a cube of side `size` (used to show reconstructions)."""
    b, g = tokens.shape[0], size // p
    x = tokens.reshape(b, g, g, g, p, p, p, 1).permute(0, 7, 1, 4, 2, 5, 3, 6)
    return x.reshape(b, 1, size, size, size)


def mae_loss(pred: torch.Tensor, x: torch.Tensor, mask: torch.Tensor, p: int) -> torch.Tensor:
    """Mean squared error on the masked tokens only, as in the MAE paper.

    The target of each token is normalised to zero mean and unit variance, which the
    MAE paper found gives better features than predicting raw intensities.
    mask: 1 = token was hidden from the encoder, 0 = visible.
    """
    target = patchify(x, p)
    mean = target.mean(dim=-1, keepdim=True)
    var = target.var(dim=-1, keepdim=True)
    target = (target - mean) / (var + 1e-6).sqrt()
    per_token = ((pred.float() - target) ** 2).mean(dim=-1)
    mask = mask.float()
    return (per_token * mask).sum() / mask.sum()


class NoduleClassifier(nn.Module):
    """ViT encoder (same architecture as the MAE encoder) + a small head: benign vs malignant.

    Built from a pretrained MAE or from scratch with exactly the same layers, so the
    comparison only measures the effect of pretraining. Dropout in the head is kept
    on at test time for MC dropout uncertainty estimates.
    """

    def __init__(self, mae=None, head_dropout: float = 0.3):
        super().__init__()
        mae = mae if mae is not None else build_mae()
        self.patch_embedding = mae.patch_embedding
        self.cls_token = mae.cls_token
        self.blocks = mae.blocks  # transformer blocks + final LayerNorm
        hidden = self.cls_token.shape[-1]
        self.head = nn.Sequential(nn.Dropout(head_dropout), nn.Linear(hidden, 1))

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """Mean of the token outputs: one vector per patch (used for the linear probe)."""
        tokens = self.patch_embedding(x)
        cls = self.cls_token.expand(tokens.shape[0], -1, -1)
        out = self.blocks(torch.cat([cls, tokens], dim=1))
        return out[:, 1:].mean(dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x)).squeeze(-1)


def build_classifier(init: str, tiny: bool = False) -> nn.Module:
    """The classifier to fine-tune or probe.

    init: 'scratch' (random weights), a path to our MAE weights, or
    'swin:<path>' for the pretrained Swin UNETR foundation model.
    """
    if init.startswith("swin:"):
        from .foundation import SwinClassifier
        return SwinClassifier(init[len("swin:"):])
    return NoduleClassifier(load_mae(None if init == "scratch" else init, tiny=tiny))
