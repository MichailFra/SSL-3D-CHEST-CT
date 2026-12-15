# Self-Supervised Pretraining on 3D Chest CT

> **Work in progress.** The data pipeline is done; pretraining and evaluation are next.

Does self-supervised pretraining help a 3D model classify lung nodules when only a few labels are available?

This project pretrains a 3D masked autoencoder (MAE) on unlabelled chest CT crops, then classifies lung nodules as benign or malignant with 10%, 25% and 100% of the labels, and compares against the same model trained from scratch.

**Data:** [LIDC-IDRI](https://www.cancerimagingarchive.net/collection/lidc-idri/) (public chest CT in DICOM, with nodules marked by up to 4 radiologists).

## Plan

| Step | Status |
|---|---|
| DICOM → 1 mm isotropic volumes → lung window → 64³ patches, with unit tests | ✅ done |
| PyTorch training loop: mixed precision, warmup + cosine LR, checkpoint/resume, W&B, multi-GPU (DDP) | ⏳ |
| 3D MAE pretraining (MONAI), mask-ratio ablation 60 / 75 / 90% | ⏳ |
| Nodule malignancy classification with 10 / 25 / 100% of labels: pretrained vs from scratch | ⏳ |
| Patient-level splits, bootstrap 95% CIs, calibration (ECE), MC dropout uncertainty | ⏳ |

## Data pipeline

For each patient (`scripts/prepare_data.py`):

1. **Download** the CT series from the NCI Imaging Data Commons (a fast cloud mirror of TCIA).
2. **Load** the DICOM slices and convert them to Hounsfield units (HU) with pylidc.
3. **Resample** to 1 × 1 × 1 mm voxels. Scans come with different voxel sizes (e.g. 0.7 × 0.7 × 2.5 mm); after resampling a 10 mm nodule is 10 voxels wide in every scan.
4. **Window** to the lung range (−1000 to 400 HU) and store as 0–255, so the network sees the contrast that matters and the patches stay small.
5. **Nodule patches:** one 64³ patch around each nodule. The label is the median of the radiologists' malignancy ratings (1–5): ≤ 2 benign, ≥ 4 malignant, 3 left out as uncertain.
6. **Unlabelled crops:** 32 random 64³ crops per scan for pretraining, skipping crops that are mostly air outside the body.
7. **Split by patient** (70 / 15 / 15), so no patient appears in both training and test data.

![Nodule patches and random crops](docs/patches.png)

*Middle slice of 64³ patches: nodules (the 3rd is a faint ground-glass nodule) and random unlabelled crops used for pretraining.*

Raw DICOM is deleted after each patient, so the run needs little disk space and can be restarted. Each patient takes about 30 seconds.

With 250 patients, pylidc's annotations give about **322 labelled nodules** (228 benign, 94 malignant); 375 nodules with a median rating of 3 are left out.

## Run

On Kaggle, open `notebooks/01_prepare_data.ipynb` (CPU, internet on). Locally:

```bash
pip install -r requirements.txt
python -m pytest -q
python scripts/prepare_data.py --n-patients 250 --out data/processed
```

## Files

| Path | What it does |
|---|---|
| `ssl3dct/preprocess.py` | Resampling, HU windowing, patch extraction, labels, patient split |
| `ssl3dct/lidc.py` | pylidc: load a scan, group annotations into nodules, cut patches |
| `ssl3dct/download.py` | Download LIDC-IDRI CT series from the Imaging Data Commons |
| `scripts/prepare_data.py` | Batch download + preprocessing, resumable |
| `tests/` | Unit tests for the preprocessing and the pylidc layer |
