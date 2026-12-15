"""CT preprocessing: resampling, HU windowing and 3D patch extraction.

Pure NumPy/SciPy, so it runs in a CPU-only session and is easy to unit test.
Volumes use pylidc's axis order: (rows, cols, slices).
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

# Lung window in Hounsfield units: air is about -1000, soft tissue 0-100, bone above 400.
HU_MIN, HU_MAX = -1000.0, 400.0
PATCH_SIZE = 64


def resample(volume: np.ndarray, spacing, new_spacing: float = 1.0) -> np.ndarray:
    """Resample a volume to isotropic voxels of `new_spacing` mm (trilinear).

    CT scans have different voxel sizes (e.g. 0.7 x 0.7 x 2.5 mm). After this,
    one voxel is the same physical size in every scan and every direction.
    """
    spacing = np.asarray(spacing, dtype=float)
    new_shape = np.maximum(np.round(np.array(volume.shape) * spacing / new_spacing), 1)
    zoom = new_shape / np.array(volume.shape)
    return ndimage.zoom(volume.astype(np.float32), zoom, order=1, mode="nearest")


def map_coords(coords, old_shape, new_shape) -> np.ndarray:
    """Map voxel coordinates from the original volume to the resampled one.

    scipy's zoom aligns the first and last voxel of each axis, so index i maps to
    i * (new - 1) / (old - 1).
    """
    old = np.asarray(old_shape, dtype=float)
    new = np.asarray(new_shape, dtype=float)
    scale = np.where(old > 1, (new - 1) / np.maximum(old - 1, 1), 1.0)
    return np.asarray(coords, dtype=float) * scale


def hu_to_uint8(hu) -> np.ndarray:
    """Clip to the lung window and scale to 0-255 (uint8 keeps the stored patches small)."""
    hu = np.clip(np.asarray(hu, dtype=np.float32), HU_MIN, HU_MAX)
    return np.round((hu - HU_MIN) / (HU_MAX - HU_MIN) * 255).astype(np.uint8)


# Voxels brighter than -950 HU are body or lung tissue rather than the air around the patient.
TISSUE_THRESHOLD = int(hu_to_uint8(-950))


def extract_patch(volume: np.ndarray, center, size: int = PATCH_SIZE, pad_value=0) -> np.ndarray:
    """Cut a size^3 cube centred on `center`, padding where it leaves the volume."""
    center = np.round(np.asarray(center)).astype(int)
    start = center - size // 2
    end = start + size

    src_lo = np.maximum(start, 0)
    src_hi = np.minimum(end, volume.shape)
    if np.any(src_hi <= src_lo):
        return np.full((size,) * 3, pad_value, dtype=volume.dtype)

    patch = volume[src_lo[0]:src_hi[0], src_lo[1]:src_hi[1], src_lo[2]:src_hi[2]]
    pad = [(lo - s, e - hi) for s, e, lo, hi in zip(start, end, src_lo, src_hi)]
    return np.pad(patch, pad, mode="constant", constant_values=pad_value)


def tissue_fraction(patch: np.ndarray, threshold: int = TISSUE_THRESHOLD) -> float:
    """Share of voxels that are tissue (not air outside the body)."""
    return float((patch > threshold).mean())


def random_crops(volume: np.ndarray, n: int, rng: np.random.Generator, size: int = PATCH_SIZE,
                 min_tissue: float = 0.5, max_tries: int = 50) -> np.ndarray:
    """Random unlabelled crops for self-supervised pretraining.

    Crops that are mostly air outside the body are rejected, so the model
    learns from anatomy rather than empty space.
    """
    crops = []
    half = size // 2
    lo = np.full(3, half)
    hi = np.maximum(np.array(volume.shape) - half, lo + 1)
    for _ in range(n * max_tries):
        if len(crops) == n:
            break
        center = rng.integers(lo, hi)
        patch = extract_patch(volume, center, size)
        if tissue_fraction(patch) >= min_tissue:
            crops.append(patch)
    if not crops:
        return np.empty((0, size, size, size), dtype=volume.dtype)
    return np.stack(crops)


def malignancy_label(ratings) -> int | None:
    """Turn radiologist malignancy ratings (1-5) into a binary label.

    Median <= 2 is benign (0), >= 4 is malignant (1). Median 3 means the
    radiologists were unsure, so the nodule is left out, as is common for LIDC-IDRI.
    """
    if len(ratings) == 0:
        return None
    median = float(np.median(ratings))
    if median <= 2:
        return 0
    if median >= 4:
        return 1
    return None


def split_patients(patient_ids, fractions=(0.7, 0.15, 0.15), seed: int = 0) -> dict[str, str]:
    """Assign each patient to train/val/test.

    Splitting by patient (not by nodule or crop) keeps all data of one person in
    one split, so the test score is not inflated by near-duplicate data.
    """
    ids = sorted(set(patient_ids))
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    n_train = int(round(fractions[0] * len(ids)))
    n_val = int(round(fractions[1] * len(ids)))
    split = {}
    for i, pid in enumerate(ids):
        split[pid] = "train" if i < n_train else "val" if i < n_train + n_val else "test"
    return split
