# Self-Supervised Pretraining on 3D Chest CT

> **Work in progress.** The data pipeline, training and evaluation code are done and tested; the GPU runs on Kaggle are next.

Does self-supervised pretraining help a 3D model classify lung nodules when only a few labels are available?

This project pretrains a 3D masked autoencoder (MAE) on unlabelled chest CT crops, then classifies lung nodules as benign or malignant with 10%, 25% and 100% of the labels, and compares against the same model trained from scratch.

**Data:** [LIDC-IDRI](https://www.cancerimagingarchive.net/collection/lidc-idri/) (public chest CT in DICOM, with nodules marked by up to 4 radiologists).

## Plan

| Step | Status |
|---|---|
| DICOM → 1 mm isotropic volumes → lung window → 64³ patches, with unit tests | ✅ done |
| PyTorch training loop: mixed precision, warmup + cosine LR, gradient clipping, checkpoint/resume, W&B, multi-GPU (DDP) | ✅ done |
| 3D MAE pretraining (MONAI), mask-ratio ablation 60 / 75 / 90% | code ✅, runs ⏳ |
| Nodule malignancy classification with 10 / 25 / 100% of labels: pretrained vs from scratch vs a public CT foundation model (fine-tuning and linear probe) | code ✅, runs ⏳ |
| Patient-level splits, bootstrap 95% CIs, calibration (ECE), MC dropout uncertainty | code ✅, runs ⏳ |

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

With 250 patients, pylidc's annotations give about **322 labelled nodules** (228 benign, 94 malignant); 375 nodules with a median rating of 3 are left out. The runs use 500 patients.

## Pretraining

A 3D masked autoencoder (MAE, He et al. 2022) learns from the unlabelled crops alone: each 64³ crop is cut into 512 cubes of 8³ voxels, most of them are hidden, and the model learns to rebuild the hidden ones from the rest. No radiologist labels are needed.

- **Model:** MONAI's `MaskedAutoEncoderViT`, ViT encoder with 8 layers and width 384 (~15M parameters), light 2-layer decoder.
- **Loss:** mean squared error on the hidden cubes only, each cube normalised to zero mean and unit variance (as in the MAE paper).
- **Only training patients** are used for pretraining, so the model never sees a test patient, not even without labels.
- **Training loop** (`ssl3dct/train.py`): step-based, fp16 mixed precision, AdamW with linear warmup and cosine decay, gradient clipping, checkpoints with automatic resume, W&B logging, and DistributedDataParallel on 2 GPUs.

## Evaluation

Two ways to measure what pretraining gives, each with 10%, 25% and 100% of the training labels:

- **Linear probe** (`scripts/linear_probe.py`): the encoder is frozen and a logistic regression is trained on its features. Fast, so each label fraction is repeated with 5 different random subsets of nodules. Compared encoders: random initialisation, the three MAE models (mask ratio 60 / 75 / 90%) and a public foundation model (below).
- **Fine-tuning** (`scripts/finetune.py`): the whole network is trained, starting from the MAE weights, from scratch (same architecture and number of steps) or from the foundation model. The checkpoint with the best validation AUC is evaluated once on the test set.

**Foundation model baseline** (`ssl3dct/foundation.py`): the Swin UNETR encoder that Tang et al. (CVPR 2022) pretrained with self-supervision on about 5,000 CT scans, with weights published by MONAI. It gets the same small head and the same evaluation. It is a much larger model trained on far more data, so it shows how close a small MAE pretrained only on this dataset gets. Its weights are loaded as plain tensors (`weights_only=True`) and our patches are rescaled to the intensity range it was pretrained with.

Reported on the test patients:

- **AUC** with a **bootstrap 95% confidence interval** (2000 resamples of the test nodules).
- **Expected calibration error (ECE):** whether a predicted 70% malignancy really means malignant 70% of the time.
- **MC dropout:** the classifier is run 30 times with dropout on; the spread of its answers is its uncertainty. The check is whether wrong predictions are more uncertain, and whether AUC is higher on the 80% most certain nodules.

## Run

On Kaggle: `notebooks/01_prepare_data.ipynb` (CPU) builds the patches, `02_pretrain_mae.ipynb` (2 × T4) pretrains, `03_evaluate.ipynb` (2 × T4) runs the linear probe and fine-tuning. Locally:

```bash
pip install -r requirements.txt
python -m pytest -q
python scripts/prepare_data.py --n-patients 500 --out data/processed
torchrun --nproc_per_node 2 scripts/pretrain_mae.py --data data/processed --mask-ratio 0.75
python scripts/linear_probe.py --data data/processed --encoder random=none --encoder mae75=checkpoints/mae-mask75/mae_final.pt
python scripts/finetune.py --data data/processed --init checkpoints/mae-mask75/mae_final.pt --label-fraction 0.1
```

## Files

| Path | What it does |
|---|---|
| `ssl3dct/preprocess.py` | Resampling, HU windowing, patch extraction, labels, patient split |
| `ssl3dct/lidc.py` | pylidc: load a scan, group annotations into nodules, cut patches |
| `ssl3dct/download.py` | Download LIDC-IDRI CT series from the Imaging Data Commons |
| `ssl3dct/data.py` | PyTorch datasets for crops and nodules, augmentation, label fractions |
| `ssl3dct/models.py` | 3D MAE, its loss, and the nodule classifier that reuses its encoder |
| `ssl3dct/train.py` | Training loop: AMP, LR schedule, checkpoints, W&B, DDP |
| `ssl3dct/metrics.py` | AUC with bootstrap CI, calibration (ECE), MC dropout |
| `ssl3dct/foundation.py` | Swin UNETR foundation model (pretrained CT encoder) as a comparison |
| `scripts/prepare_data.py` | Batch download + preprocessing, resumable |
| `scripts/pretrain_mae.py` | MAE pretraining on one or two GPUs, resumable |
| `scripts/linear_probe.py` | Frozen-encoder evaluation over label fractions and subsets |
| `scripts/finetune.py` | Full fine-tuning (pretrained or from scratch), test metrics |
| `tests/` | Unit tests: preprocessing, pylidc layer, model, loss, training loop and resume, metrics, end-to-end runs of every script |
