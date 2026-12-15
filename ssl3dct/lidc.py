"""LIDC-IDRI access through pylidc: load a CT scan, find its nodules, cut patches.

pylidc (the standard library for LIDC annotations) is old and uses names that
newer NumPy, SciPy and Python removed. `import_pylidc()` adds them back before
importing it.
"""

from __future__ import annotations

import configparser
import sys
from pathlib import Path

import numpy as np

from . import preprocess as pp


def import_pylidc():
    """Import pylidc after restoring the old names it still uses."""
    for name, typ in (("int", int), ("float", float), ("bool", bool)):
        if not hasattr(np, name):
            setattr(np, name, typ)
    if not hasattr(configparser, "SafeConfigParser"):  # removed in Python 3.12
        configparser.SafeConfigParser = configparser.ConfigParser
    try:
        import scipy.ndimage.morphology  # noqa: F401
    except ImportError:  # removed in newer SciPy; same function now lives in scipy.ndimage
        import scipy.ndimage
        sys.modules["scipy.ndimage.morphology"] = scipy.ndimage

    import pylidc
    return pylidc


def write_pylidc_config(dicom_root: str | Path) -> None:
    """Tell pylidc where the downloaded DICOM folders are (~/.pylidcrc)."""
    conf = Path.home() / ".pylidcrc"
    conf.write_text(f"[dicom]\npath = {Path(dicom_root).resolve()}\nwarn = True\n")


def find_nodules(scan) -> list[dict]:
    """Group the radiologists' annotations into nodules (one entry per physical nodule).

    Each LIDC nodule was marked by up to 4 radiologists. The centre is the mean of
    their centroids, in voxel coordinates of the original volume.
    """
    nodules = []
    for anns in scan.cluster_annotations(verbose=False):
        ratings = [a.malignancy for a in anns]
        nodules.append({
            "centroid": np.mean([a.centroid for a in anns], axis=0),
            "ratings": ratings,
            "n_readers": len(anns),
            "diameter_mm": float(np.mean([a.diameter for a in anns])),
            "label": pp.malignancy_label(ratings),
        })
    return nodules


def process_scan(scan, rng: np.random.Generator, n_crops: int = 32,
                 size: int = pp.PATCH_SIZE) -> dict:
    """Turn one CT scan into stored arrays.

    Steps: DICOM -> Hounsfield units (pylidc) -> 1 mm isotropic voxels -> lung
    window as uint8 -> one patch per labelled nodule + random unlabelled crops.
    """
    volume_hu = scan.to_volume(verbose=False)
    spacing = (scan.pixel_spacing, scan.pixel_spacing, scan.slice_spacing)

    resampled = pp.resample(volume_hu, spacing)
    volume = pp.hu_to_uint8(resampled)

    patches, meta = [], []
    for nod in find_nodules(scan):
        if nod["label"] is None:
            continue
        center = pp.map_coords(nod["centroid"], volume_hu.shape, volume.shape)
        patches.append(pp.extract_patch(volume, center, size))
        meta.append({
            "label": nod["label"],
            "malignancy_median": float(np.median(nod["ratings"])),
            "n_readers": nod["n_readers"],
            "diameter_mm": nod["diameter_mm"],
        })

    empty = np.empty((0, size, size, size), dtype=np.uint8)
    return {
        "nodules": np.stack(patches) if patches else empty,
        "nodule_meta": meta,
        "crops": pp.random_crops(volume, n_crops, rng, size),
    }
