"""Download LIDC-IDRI CT series from the NCI Imaging Data Commons (IDC).

IDC hosts the same DICOM files as The Cancer Imaging Archive (TCIA) in public
cloud buckets, so downloads are much faster than from the TCIA server.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

COLLECTION = "lidc_idri"


@lru_cache(maxsize=1)
def _client():
    from idc_index import IDCClient

    return IDCClient()


def list_ct_series() -> pd.DataFrame:
    """All CT series of LIDC-IDRI (the collection also has chest X-rays, which we skip)."""
    index = _client().index
    series = index[(index["collection_id"] == COLLECTION) & (index["Modality"] == "CT")]
    if series.empty:
        raise RuntimeError("No LIDC-IDRI CT series found in the IDC index.")
    return series[["PatientID", "SeriesInstanceUID"]].reset_index(drop=True)


def choose_patients(series: pd.DataFrame, n_patients: int, seed: int = 0) -> list[str]:
    """A fixed random subset of patients, so the same seed always gives the same data."""
    patients = sorted(series["PatientID"].unique())
    rng = np.random.default_rng(seed)
    chosen = rng.choice(patients, size=min(n_patients, len(patients)), replace=False)
    return sorted(chosen.tolist())


def download_patient(series: pd.DataFrame, patient_id: str, raw_root: str | Path) -> list[str]:
    """Download all CT series of one patient into raw_root/<patient_id>/<series_uid>/.

    This layout is what pylidc expects when it searches for a scan's DICOM files.
    """
    uids = series.loc[series["PatientID"] == patient_id, "SeriesInstanceUID"].tolist()
    _client().download_from_selection(
        downloadDir=str(raw_root),
        seriesInstanceUID=uids,
        dirTemplate="%PatientID/%SeriesInstanceUID",
        quiet=True,
        show_progress_bar=False,
    )
    return uids
