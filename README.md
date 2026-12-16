# Self-Supervised Pretraining on 3D Chest CT

Can a 3D model learn useful features from unlabelled CT scans, and does that help when only a few labelled lung nodules are available?

I pretrain a 3D masked autoencoder on random crops of chest CT, then use its encoder to classify lung nodules as benign or malignant. The comparison is against the same model trained from scratch and against a public CT foundation model, with 10%, 25% and 100% of the training labels.

Status: the code is finished and tested. The GPU runs on Kaggle are in progress, and results will be added here.

```mermaid
flowchart LR
    A[Chest CT scans<br/>LIDC-IDRI, DICOM] --> B[Preprocessing<br/>1 mm voxels, lung window]
    B --> C[Random 64³ crops<br/>no labels]
    B --> D[64³ nodule patches<br/>benign / malignant]
    C --> E[Masked autoencoder<br/>pretraining]
    E --> F[Pretrained encoder]
    F --> G[Nodule classifier<br/>10%, 25%, 100% of labels]
    D --> G
    G --> H[Compared with training from scratch<br/>and a CT foundation model]
```

## Data

[LIDC-IDRI](https://www.cancerimagingarchive.net/collection/lidc-idri/): about 1,000 chest CT scans in DICOM, where up to four radiologists marked each nodule and rated its malignancy from 1 to 5. I use 500 patients.

Preprocessing, per patient (`scripts/prepare_data.py`):

1. Download the scan from the NCI Imaging Data Commons and read it in Hounsfield units with pylidc.
2. Resample to 1 mm voxels in every direction, so a nodule has the same size in voxels in every scan.
3. Clip to the lung window (-1000 to 400 HU) and store as 8-bit.
4. Cut a 64³ cube around each nodule. The label is the median radiologist rating: 1-2 benign, 4-5 malignant. Nodules with a median of 3 are left out.
5. Cut 32 random 64³ cubes per scan for pretraining (cubes that are mostly air are skipped).
6. Split by patient into train / validation / test (70 / 15 / 15).

![Example patches](docs/patches.png)

Middle slice of some patches: three nodules and two random crops. The third image is a faint ground-glass nodule.

## Method

**Pretraining.** A masked autoencoder (He et al., 2022) cuts each 64³ crop into 512 small cubes, hides 75% of them and learns to reconstruct the hidden part. This needs no labels. The model is MONAI's 3D `MaskedAutoEncoderViT` with a small ViT encoder (8 layers, width 384). I also train with 60% and 90% masking to see how the mask ratio matters. Only training patients are used, so the test patients are never seen.

![What the encoder sees at each mask ratio](docs/masking.png)

The middle slice of a 64³ patch (here one around a nodule), cut into cubes of 8×8×8 voxels. The grey cubes are hidden from the encoder, and the model has to rebuild them from the rest.

The training loop (`ssl3dct/train.py`) is written in plain PyTorch: mixed precision, AdamW with warmup and cosine decay, gradient clipping, checkpoints that let a run continue after Kaggle stops it, W&B logging, and DistributedDataParallel on two GPUs.

**Classification.** Two ways to test the pretrained encoder:

- Linear probe: the encoder is frozen and a logistic regression is trained on its features. This is fast, so each label fraction is repeated on 5 random subsets of nodules.
- Fine-tuning: the whole network is trained. The checkpoint with the best validation AUC is evaluated once on the test set.

Both are run for the MAE encoder, the same architecture with random weights, and the Swin UNETR encoder from Tang et al. (2022), which was pretrained on about 5,000 CT scans. That last one is a much bigger model trained on much more data, so it shows how close a small model pretrained on one dataset can get.

**Metrics.** Test AUC with a bootstrap 95% confidence interval, expected calibration error (ECE) before and after Platt scaling on the validation set, and MC dropout (30 forward passes with dropout on) to check whether the model is less certain on the cases it gets wrong.

## Results

Coming soon: test AUC for each model at 10%, 25% and 100% of labels, the mask-ratio comparison, calibration, and example reconstructions from the masked autoencoder.

## Running it

The three notebooks in `notebooks/` run everything on Kaggle: `01_prepare_data` (CPU), `02_pretrain_mae` and `03_evaluate` (2 x T4 GPUs). Locally:

```bash
pip install -r requirements.txt
python -m pytest -q
python scripts/prepare_data.py --n-patients 500 --out data/processed
torchrun --nproc_per_node 2 scripts/pretrain_mae.py --data data/processed --mask-ratio 0.75
python scripts/linear_probe.py --data data/processed --encoder random=none --encoder mae75=checkpoints/mae-mask75/mae_final.pt
python scripts/finetune.py --data data/processed --init checkpoints/mae-mask75/mae_final.pt --label-fraction 0.1
```

## Code

```
ssl3dct/
  preprocess.py   resampling, windowing, patches, labels, patient split
  lidc.py         reading scans and nodule annotations with pylidc
  download.py     download from the Imaging Data Commons
  data.py         PyTorch datasets and augmentation
  models.py       3D MAE, its loss, and the nodule classifier
  foundation.py   Swin UNETR encoder used for comparison
  train.py        training loop
  metrics.py      AUC with confidence intervals, ECE, MC dropout
scripts/          prepare_data, pretrain_mae, linear_probe, finetune
tests/            unit tests and small end-to-end runs of each script
```

## References

- Armato et al., [The Lung Image Database Consortium (LIDC) and Image Database Resource Initiative (IDRI): A Completed Reference Database of Lung Nodules on CT Scans](https://doi.org/10.1118/1.3528204), Medical Physics, 2011.
- Armato et al., [Data from LIDC-IDRI](https://doi.org/10.7937/K9/TCIA.2015.LO9QL9SX), The Cancer Imaging Archive, 2015 (dataset, CC BY 3.0).
- He et al., [Masked Autoencoders Are Scalable Vision Learners](https://arxiv.org/abs/2111.06377), CVPR 2022.
- Tang et al., [Self-Supervised Pre-Training of Swin Transformers for 3D Medical Image Analysis](https://arxiv.org/abs/2111.14791), CVPR 2022.
- Gal and Ghahramani, [Dropout as a Bayesian Approximation](https://arxiv.org/abs/1506.02142), ICML 2016.
- Guo et al., [On Calibration of Modern Neural Networks](https://arxiv.org/abs/1706.04599), ICML 2017.
