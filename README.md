# ksdd2-label-efficiency

**Surface defect detection on a production line: unsupervised (PatchCore) vs. supervised segmentation with few labels.**

When defective samples are scarce, is it better to use an unsupervised anomaly detector trained only on normal parts, or a supervised segmentation model trained on a handful of annotated defects? This repository compares both on [KolektorSDD2](https://go.vicos.si/kolektorsdd2) under a controlled label budget.

Course project for YMH449 Image Processing, Ankara University.

## Main finding

- **Image level (AP<sub>det</sub>):** PatchCore with zero defect labels (92.1 ± 0.3) is only surpassed by the U-Net trained on all 209 annotated defects (93.6 ± 0.4).
- **Pixel level (AP<sub>loc</sub>):** the U-Net overtakes PatchCore between 16 and 53 labels (60.0 → 71.1 vs. 64.2).
- **Segmentation (Dice):** the U-Net is ahead from 16 labels on. PatchCore finds small defects but outlines them poorly.

## Results

KSDD2 test set (894 normal, 110 defective images), all values in %. *N* is the number of annotated defective training images. PatchCore and U-Net: mean ± std over three seeds. The classical baseline is deterministic.

| Method | *N* | AP<sub>det</sub> | AP<sub>loc</sub> | AUROC<sub>det</sub> | AUROC<sub>loc</sub> | Dice |
|---|---:|---:|---:|---:|---:|---:|
| Classical | 0 | 72.8 | 30.6 | 91.6 | 89.5 | 54.7 |
| PatchCore | 0 | 92.1 ± 0.3 | 64.2 ± 0.0 | 97.5 ± 0.1 | 99.0 ± 0.1 | 51.0 ± 0.4 |
| U-Net | 5 | 74.7 ± 5.6 | 34.7 ± 5.3 | 88.0 ± 1.0 | 69.7 ± 7.3 | 43.6 ± 3.1 |
| U-Net | 16 | 88.0 ± 1.2 | 60.0 ± 1.1 | 95.4 ± 0.7 | 92.8 ± 2.0 | 57.5 ± 0.6 |
| U-Net | 53 | 90.0 ± 1.2 | 71.1 ± 1.7 | 95.2 ± 0.6 | 95.2 ± 1.4 | 60.9 ± 3.1 |
| U-Net | 126 | 91.2 ± 0.9 | 79.5 ± 1.2 | 95.8 ± 1.2 | 98.2 ± 0.5 | 66.0 ± 0.7 |
| U-Net | 209 | 93.6 ± 0.4 | 82.9 ± 2.8 | 97.8 ± 0.6 | 99.3 ± 0.1 | 68.1 ± 1.5 |

![Label efficiency](figures/label_efficiency.png)

Per-run results are in [`results/`](results/) and the summary in [`results/summary.csv`](results/summary.csv).

## Methods

| Method | Labels | Training | Key settings |
|---|---|---|---|
| Classical | normal only | none | grayscale, per-image standardisation, absolute difference to the mean normal image, Gaussian σ = 4 |
| PatchCore | normal only | none (frozen backbone) | WideResNet-50 (ImageNet), layer2 + layer3, 500 normal images, 1% greedy coreset |
| U-Net | *N* defects + all normals | 30 epochs | ResNet-34 encoder (ImageNet), BCE + Dice, balanced sampling, best epoch by validation AP<sub>loc</sub> |

All methods share the same evaluation: maps are normalised with validation min/max, and the Dice threshold is chosen on the validation set.

Ablations: label budget *N* ∈ {5, 16, 53, 126, 209} for the U-Net and coreset ratio ∈ {1%, 5%, 10%} for PatchCore.

## Data

- **Dataset:** KolektorSDD2, 3,335 images with pixel-level masks, licence [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The dataset is not included in this repository.
- **Download:** `01_data.ipynb` downloads the archive from <https://go.vicos.si/kolektorsdd2> (814 MB).
- **Splits:** a stratified 15% of the official training set is held out for validation (`random_state=42`). The official test set is unchanged. Nested label subsets are drawn with seeds 0, 1, 2. The resulting split file is [`splits/splits.csv`](splits/splits.csv).
- **Leakage check:** no exact (MD5) or near (perceptual hash, Hamming ≤ 4) duplicates across splits.
- One duplicate pair in the archive (`10301 (copy)`) is byte-identical to the original and is excluded.

| Split | Normal | Defective |
|---|---:|---:|
| Train | 1,772 | 209 |
| Validation | 313 | 37 |
| Test | 894 | 110 |

## How to run

The notebooks are written for Google Colab and store data and results on Google Drive.

1. Create the folder `MyDrive/ksdd2` on Google Drive and copy [`src/common.py`](src/common.py) into it.
2. Run the notebooks in order:

| Notebook | What it does | Runtime | Time (T4) |
|---|---|---|---|
| `01_data.ipynb` | download, duplicate and leakage checks, splits | CPU | a few minutes |
| `02_classical.ipynb` | classical baseline | CPU | < 1 min |
| `03_patchcore.ipynb` | PatchCore, coreset ablation, seed repeats | GPU | ~4 min per run |
| `04_unet.ipynb` | U-Net for 5 label budgets × 3 seeds | GPU | ~7 min per run |
| `05_results.ipynb` | tables, figures, size and error analysis | CPU | a few minutes |

Each notebook reads the outputs of the previous ones from Drive. Test score maps (`*.npy`) are saved there for `05_results.ipynb` but are not part of this repository because of their size.

**Using a different folder:** all paths come from the `DRIVE` variable in `src/common.py` (default `/content/drive/MyDrive/ksdd2`). Change it there and in the `sys.path.append(...)` line at the top of each notebook.

## Reproducibility

- **Hardware:** single NVIDIA T4 (16 GB) on Google Colab.
- **Compute:** about 7 minutes per U-Net run and 4 minutes per PatchCore run. All experiments together take under three hours.
- **Seeds:** fixed for the data split (42), label subsets and training (0, 1, 2), and PatchCore sampling.
- **Dependencies:** see [`requirements.txt`](requirements.txt).

## Repository structure

```
├── src/common.py      shared loading, normalisation and metric code
├── notebooks/         01–05, run in order
├── splits/splits.csv  train / val / test split and label subsets
├── results/           per-run JSON files and summary.csv
└── figures/           figures used in the paper
```

## Data licence

KolektorSDD2 is © its authors and distributed under CC BY-NC-SA 4.0. If you use the dataset, please cite:

> J. Božič, D. Tabernik and D. Skočaj, "Mixed supervision for surface-defect detection: From weakly to fully supervised learning," *Computers in Industry*, vol. 129, 2021.
