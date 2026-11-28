# CP-Flow: Constraint-Preserving One-Step Flow for Multivariate Climate Downscaling

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.2-EE4C2C?logo=pytorch&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-12.1-76B900?logo=nvidia&logoColor=white)

One-step probabilistic downscaling of hourly ERA5 (0.25°) to ERA5-Land (0.1°) over Vietnam for five near-surface variables (t2m, u10, v10, d2m, tp).

## Overview

- **Teacher:** a conditional flow-matching model generates the ERA5-Land residual relative to bilinear ERA5 (49 NFE).
- **Student:** a one-step student distilled with the OFTSR trajectory scheme plus a **fair CRPS data term**, so it learns from the data and can surpass its teacher (1 NFE per member).
- **Constraints:** every member satisfies `d2m ≤ t2m` and `tp ≥ 0` by construction.

## Repository Structure

```
CP-Flow/
├── data/        # Download, preprocessing and the study-area figure
├── src/         # Dataset, network, training scripts, paths.py
├── inference/   # Predictions, paper tables and figures
├── isd/         # NOAA ISD station data
└── environment.yml
```

## Setup

```bash
conda env create -f environment.yml
conda activate CP-Flow
export CPFLOW_DATA=/path/to/data   # where data, samples and caches go (default: data_store/)
```

A [CDS API key](https://cds.climate.copernicus.eu/how-to-api) is needed to download ERA5 and ERA5-Land. All locations are set in [`src/paths.py`](src/paths.py), which reads `CPFLOW_DATA`. Trained models go to `model_checkpoint/`, figures to `plots/` and `figures/`. All commands below run from the repository root.

## Trained models

The trained checkpoints are attached to the [v1.0.0 release](https://github.com/SIMOGroup/CP-Flow/releases/tag/v1.0.0). Download them into `model_checkpoint/` to run inference without training:

```bash
mkdir -p model_checkpoint && cd model_checkpoint
for f in student_crps0.3 student_crps0.1 student_crps0.03 student flowmatching diffusion unet; do
    wget https://github.com/SIMOGroup/CP-Flow/releases/download/v1.0.0/$f.pt
done
```

| File                  | Model                                        |
| --------------------- | -------------------------------------------- |
| `student_crps0.3.pt`  | **CP-Flow** (one-step student, λ_CRPS = 0.3) |
| `student_crps0.1.pt`  | Student, λ_CRPS = 0.1 (ablation)             |
| `student_crps0.03.pt` | Student, λ_CRPS = 0.03 (ablation)            |
| `student.pt`          | Student without the CRPS term (ablation)     |
| `flowmatching.pt`     | Flow-matching teacher (49 NFE)               |
| `diffusion.pt`        | EDM baseline (99 NFE)                        |
| `unet.pt`             | Deterministic U-Net baseline                 |

## Data

**Download:**

```bash
python data/download_era5_train.py        # ERA5, five variables, 2016–2025
python data/download_era5land_train.py    # ERA5-Land, five variables, 2016–2025
python data/download_era5land_static.py   # ERA5-Land land-sea mask and geopotential
python isd/download_isd.py                # ISD stations (the 2025 subset is already included)
```

**Preprocess:**

```bash
python data/combine_era5land.py           # yearly ERA5-Land files with de-accumulated precipitation
python data/convert_to_zarr.py            # NetCDF → Zarr
python data/compute_normstats_land.py     # copy the printed statistics into src/Dataset.py
```

## Training

```bash
python src/TrainUnet.py
python src/TrainDiffusion.py
python src/TrainFlowMatching.py                  # teacher
python src/TrainStudent.py                       # student without the CRPS term
python src/TrainStudentCrps.py                   # CP-Flow, λ_CRPS = 0.3
python src/TrainStudentCrps.py --w_crps 0.03     # ablation (also 0.1)
```

The defaults are the settings of the paper; `--help` lists them (`--epochs`, `--patience`, `--batch_size`, `--accum`, `--lr`, `--out`). Each script saves its best checkpoint to `model_checkpoint/` under the name the inference scripts load, with a `.json` file of its settings and results next to it. The students start from the teacher, train for up to 20 epochs and stop after 3 epochs without improvement in the validation CRPS of their EMA weights. λ_CRPS = 0.3 was selected on the 2024 validation year. Logs, loss curves and resumable states go to `runs/`.

## Inference

```bash
python inference/save_truth.py            # ERA5-Land reference for 2025
python inference/run_all_predictions.py   # bilinear ERA5, U-Net, EDM, FM
python inference/run_students.py          # CP-Flow and the λ_CRPS ablation students
```

## Reproduce the Paper

Run with `python inference/<script>.py`, except the study-area figure (`python data/plot_study_area.py`). Scores are cached, so a rerun only computes what is missing. Apart from the control-time sweep, the evaluation runs on CPU.

| Script                              | Reproduces                                       |
| ----------------------------------- | ------------------------------------------------ |
| `compare_grid_scores.py`            | CRPS, MAE and SSR, including the λ_CRPS ablation |
| `compare_cor.py` · `compare_auc.py` | COR and AUC                                      |
| `compare_seasonal_skill.py`         | Seasonal CRPSS and BSS                           |
| `compare_control_time.py`           | Control-time sweep (GPU)                         |
| `compare_value_indices.py`          | VALUE indices of the members                     |
| `compare_stations.py`               | ISD station scores                               |
| `check_constraints.py`              | Constraint violations                            |
| `plot_bias_correlation.py`          | One-point correlation maps                       |
| `plot_ssr_rank.py`                  | Spread-skill and rank histograms                 |
| `data/plot_study_area.py`           | Study-area figure                                |
