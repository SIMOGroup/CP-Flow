# CP-Flow: Constraint-Preserving One-Step Flow for Multivariate Climate Downscaling

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.2-EE4C2C?logo=pytorch&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-12.1-76B900?logo=nvidia&logoColor=white)

One-step probabilistic downscaling of hourly ERA5 (0.25°) to ERA5-Land (0.1°) over Vietnam for five near-surface variables (t2m, u10, v10, d2m, tp).

## ✨ Overview

- 🎓 **Teacher:** a conditional flow-matching model generates the ERA5-Land residual relative to bilinear ERA5 (49 NFE).
- ⚡ **Student:** a one-step student distilled with the OFTSR trajectory scheme plus a **fair CRPS data term**, so it learns from the data and can surpass its teacher (1 NFE per member).
- 🔒 **Constraints:** every member satisfies `d2m ≤ t2m` and `tp ≥ 0` by construction.

## 📈 Highlights

30-member ensembles for all 8760 hours of 2025 on one NVIDIA H100:

| Model                 | NFE | Test-year time | CRPS vs. CP-Flow  |
| --------------------- | --: | -------------: | ----------------- |
| EDM                   |  99 |        46.74 h | 15.5–52.1% higher |
| Flow-matching teacher |  49 |        22.83 h | 2.4–13.2% higher  |
| **CP-Flow**           |   **1** |   **31.6 min** | **lowest for all 5 variables** |

CP-Flow's members also have the lowest or tied-lowest error in 38 of 42 seasonal distribution and extreme indices, with no constraint violations.

## 📁 Repository Structure

```
CP-Flow/
├── data/        # Download and preprocessing
├── src/         # Dataset, network, training scripts
├── inference/   # Predictions, paper tables and figures
├── isd/         # NOAA ISD station data
└── environment.yml
```

## 🛠️ Setup

```bash
conda env create -f environment.yml
conda activate climatediffuse
```

A [CDS API key](https://cds.climate.copernicus.eu/how-to-api) is needed to download ERA5 and ERA5-Land. Data paths are set at the top of each script.

## 📥 Data

**Download** (from `data/`):

```bash
cd data/
python download_era5_train.py        # ERA5 dynamic fields, 2016–2025
python download_era5_static.py       # ERA5 static fields
python download_era5land_train.py    # ERA5-Land dynamic fields, 2016–2025
python download_era5land_static.py   # ERA5-Land static fields (land_static.nc)
cd ../isd/ && python download_isd.py # ISD stations (2025 subset already included)
```

**Preprocess** (from `data/`):

```bash
cd ../data/
python combine_era5land.py           # yearly ERA5-Land files with de-accumulated precipitation
python convert_to_zarr.py            # NetCDF → Zarr
python compute_normstats_land.py     # copy the printed statistics into src/Dataset.py
```

## 📦 Pretrained Checkpoints

Download the weights from the [Releases page](https://github.com/SIMOGroup/CP-Flow/releases) into `model_final/` at the repository root:

| File | Model |
| ---- | ----- |
| `distill_crps0.1.pt` | ⭐ **CP-Flow** (λ_CRPS = 0.1) |
| `flowmatching.pt` · `diffusion.pt` · `unet.pt` | Teacher (FM), EDM and U-Net baselines |
| `distill.pt` · `distill_crps0.03.pt` · `distill_crps0.3.pt` | Ablation students (λ_CRPS = 0, 0.03, 0.3) |

## 🧠 Training

Run from the repository root (checkpoints are saved to `model_final/`):

```bash
python src/TrainUnet.py
python src/TrainDiffusion.py
python src/TrainFlowMatching.py
python src/TrainDistill.py           # student without the CRPS term
python src/TrainDistillCrps.py       # CP-Flow (set w_crps in main() for the ablation)
```

Rename the student outputs to the file names in the table above.

## 🚀 Inference

Run from `inference/`:

```bash
cd inference/
python save_truth.py            # ERA5-Land reference for 2025
python run_all_predictions.py   # bilinear, U-Net, EDM, FM, student without the CRPS term
python run_mcdropout.py         # CP-Flow and the λ_CRPS ablation students
```

## 📊 Reproduce the Paper

| Script | Reproduces |
| ------ | ---------- |
| `compare_grid_scores.py` | CRPS, MAE and SSR (Tables I–II) |
| `compare_cor.py` · `compare_auc.py` | COR and AUC (Table I) |
| `compare_seasonal_skill.py` | Seasonal CRPSS and BSS (Section IV-A) |
| `compare_control_time.py` | Control-time sweep (Section IV-B) |
| `compare_value_indices.py` | VALUE indices of members (Section IV-C) |
| `plot_bias_correlation.py` | One-point correlation maps (Fig. 1) |
| `compare_stations.py` | ISD station scores (Section IV-E) |
| `check_constraints.py` | Constraint violations (Section II-D) |
| `plot_rank_histograms.py` | Rank histograms |
