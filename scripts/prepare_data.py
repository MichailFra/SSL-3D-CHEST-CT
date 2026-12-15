"""Download LIDC-IDRI patients in batches, preprocess them and keep only the patches.

Raw DICOM (~100 MB per patient) is deleted as soon as a patient is processed,
so the whole run needs little disk space. Finished patients are skipped, so
the script can be stopped and restarted.

    python scripts/prepare_data.py --n-patients 250 --out /kaggle/working/processed

Output, per patient: <out>/patients/<patient_id>.npz with
  nodules  (n, 64, 64, 64) uint8   one patch per labelled nodule
  crops    (m, 64, 64, 64) uint8   random unlabelled crops for pretraining
and at the end: nodules.csv, patients.csv (with the train/val/test split).
"""

import argparse
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ssl3dct import download, lidc, preprocess as pp  # noqa: E402


def process_patient(pl, pid, uids, rng, n_crops):
    """Preprocess every downloaded CT scan of one patient that pylidc has annotations for."""
    scans = pl.query(pl.Scan).filter(pl.Scan.patient_id == pid).all()
    scans = [s for s in scans if s.series_instance_uid in set(uids)]
    nodules, crops, meta = [], [], []
    for scan in scans:
        out = lidc.process_scan(scan, rng, n_crops=n_crops)
        nodules.append(out["nodules"])
        crops.append(out["crops"])
        meta += [{**m, "series_uid": scan.series_instance_uid} for m in out["nodule_meta"]]
    if not scans:
        return None
    return np.concatenate(nodules), np.concatenate(crops), meta


def write_tables(out_dir: Path, seed: int):
    """Collect per-patient metadata into nodules.csv and patients.csv with the split."""
    patient_rows, nodule_rows = [], []
    for f in sorted((out_dir / "patients").glob("*.npz")):
        with np.load(f, allow_pickle=True) as d:
            meta = list(d["nodule_meta"])
            patient_rows.append({"patient_id": f.stem, "n_nodules": len(d["nodules"]),
                                 "n_crops": len(d["crops"])})
        nodule_rows += [{"patient_id": f.stem, "index": i, **m} for i, m in enumerate(meta)]

    split = pp.split_patients([r["patient_id"] for r in patient_rows], seed=seed)
    patients = pd.DataFrame(patient_rows)
    patients["split"] = patients["patient_id"].map(split)
    nodules = pd.DataFrame(nodule_rows)
    if not nodules.empty:
        nodules["split"] = nodules["patient_id"].map(split)

    patients.to_csv(out_dir / "patients.csv", index=False)
    nodules.to_csv(out_dir / "nodules.csv", index=False)
    print(f"\n{len(patients)} patients, {len(nodules)} labelled nodules")
    if not nodules.empty:
        print(nodules.groupby(["split", "label"]).size().unstack(fill_value=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--n-patients", type=int, default=250)
    parser.add_argument("--n-crops", type=int, default=32, help="unlabelled crops per scan")
    parser.add_argument("--out", default="data/processed")
    parser.add_argument("--raw", default="/tmp/lidc_raw", help="temporary DICOM folder")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--patients", nargs="*", help="specific patient IDs instead of a random subset (for testing)")
    args = parser.parse_args()

    out_dir = Path(args.out)
    (out_dir / "patients").mkdir(parents=True, exist_ok=True)
    raw = Path(args.raw)
    raw.mkdir(parents=True, exist_ok=True)

    pl = lidc.import_pylidc()
    lidc.write_pylidc_config(raw)

    series = download.list_ct_series()
    patients = args.patients or download.choose_patients(series, args.n_patients, args.seed)
    print(f"{len(patients)} patients chosen")

    for i, pid in enumerate(patients, 1):
        target = out_dir / "patients" / f"{pid}.npz"
        if target.exists():
            continue
        start = time.time()
        try:
            uids = download.download_patient(series, pid, raw)
            result = process_patient(pl, pid, uids, np.random.default_rng([args.seed, i]), args.n_crops)
            if result is None:
                print(f"[{i}/{len(patients)}] {pid}: no annotated scan in pylidc, skipped")
                continue
            nodules, crops, meta = result
            np.savez_compressed(target, nodules=nodules, crops=crops,
                                nodule_meta=np.array(meta, dtype=object))
            print(f"[{i}/{len(patients)}] {pid}: {len(nodules)} nodules, {len(crops)} crops "
                  f"({time.time() - start:.0f}s)")
        except Exception as e:  # one broken scan should not stop a multi-hour run
            print(f"[{i}/{len(patients)}] {pid}: FAILED {type(e).__name__}: {e}")
            with open(out_dir / "failed.txt", "a") as f:
                f.write(f"{pid}\t{type(e).__name__}: {e}\n")
        finally:
            shutil.rmtree(raw / pid, ignore_errors=True)

    write_tables(out_dir, args.seed)


if __name__ == "__main__":
    main()
