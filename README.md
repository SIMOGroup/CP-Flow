# Physically Constrained One-Step Flow Distillation for Multivariate Probabilistic Climate Downscaling over Vietnam

Reference implementation of **CP-Flow** (Constraint-Preserving Flow), a residual-based framework combining conditional flow matching, one-step distillation, and analytic output reconstruction for paired ERA5 → ERA5-Land downscaling over Vietnam.

## Overview

Probabilistic climate downscaling is needed to produce high-resolution meteorological fields for impact assessment, yet current generative approaches often require costly iterative sampling and can output physically inconsistent multivariate states. Recent diffusion and flow-based methods improve spatial realism and uncertainty representation, but their computational cost limits large ensemble use and existing fast samplers rarely enforce exact physical validity. This work studies paired downscaling from ERA5 to ERA5-Land over Vietnam for five near-surface variables and targets three challenges at once: efficient sampling, multivariate probabilistic skill, and guaranteed feasible outputs.

We propose CP-Flow, a residual-based framework that combines conditional flow matching, one-step distillation, and analytic output reconstruction. The teacher learns stochastic residual transport, the distilled student generates each ensemble member in one network evaluation, and two constrained maps guarantee that dewpoint does not exceed air temperature and precipitation is nonnegative. In the full 2025 test year, a 30-member ensemble over 8760 hourly fields is generated in 31.60 minutes, compared with 22.83 hours for the flow-matching teacher and 46.74 hours for EDM, equivalent to 43.3× and 88.7× faster generation. Student CRPS remains within 5.1 to 13.8 percent of the teacher, and all tested physical violations are reduced to zero after reconstruction. These results demonstrate a practical route to fast and physically valid probabilistic downscaling for operational-scale use.

![CP-Flow framework](figures/framework.png)

---

## Highlights

**Sampling efficiency** — 30-member ensemble over all 8760 hourly fields of 2025 on a single NVIDIA H100:

| Model                     | NFE / member | Full-year runtime | Speedup vs. distill |
| ------------------------- | -----------: | ----------------: | ------------------: |
| EDM diffusion             |           99 |           46.74 h |        88.7× slower |
| Flow Matching teacher     |           49 |           22.83 h |        43.3× slower |
| **Distill (student)**     |        **1** |     **31.60 min** |            **1.0×** |

**Physical validity** — student ensemble, averaged across 30 members over 2025:

| Constraint         | Raw output | After hard reconstruction |
| ------------------ | ---------: | ------------------------: |
| d2m > t2m          |    0.16 %  |                **0.00 %** |
| tp < 0             |   22.14 %  |                **0.00 %** |

The distilled student retains 86–95 % of the teacher's CRPS while running 43.3× faster, and the two hard reconstruction maps drive all tested physical violations to exactly zero.

---

## Repository Structure

```
CP-Flow/
├── data/               # ERA5 / ERA5-Land download, deaccumulation, Zarr, normstats
├── src/                # Model architectures, training scripts, sampling
├── inference/          # Prediction generation and evaluation scripts
├── isd/                # NOAA ISD station data for external validation
├── figures/            # Paper figures (framework, data pipeline, snapshots)
├── plots/              # Generated evaluation plots
├── model_unet/         # UNet baseline checkpoint (unet.pt)
├── model_diffusion/    # EDM diffusion checkpoint (diffusion.pt)
├── model_fm/           # Flow Matching teacher checkpoint (flowmatching.pt)
├── model_distill/      # One-step distilled student checkpoint (distill.pt)
├── model_checkpoint/   # Training intermediates and best-so-far weights
└── environment.yml     # Conda environment specification
```

---

## Requirements

Create the conda environment from the provided YAML file:

```bash
conda env create -f environment.yml
conda activate climatediffuse
```

Key dependencies: Python 3.10, PyTorch 2.2 with CUDA 12.1, xarray, cdsapi, cartopy, torchdiffeq.

A CDS API key is required to download ERA5 and ERA5-Land data. Follow the setup instructions at https://cds.climate.copernicus.eu/how-to-api.

---

## Download Dataset

All data-preparation scripts live in the `data/` folder and should be **run from that folder**.

![Data pipeline - ERA5 inputs, static fields, ERA5-Land target, and residual](figures/datamodels.png)

### 1. ERA5 coarse inputs (0.25°)

```bash
cd data/

# Dynamic fields (t2m, u10, v10, d2m, tp) - 2016–2025
python download_era5_train.py

# Static fields (land–sea mask, geopotential)
python download_era5_static.py
```

### 2. ERA5-Land high-resolution targets (0.1°)

```bash
# Dynamic fields - 2016–2025, downloaded month by month into era5land_tmp/
python download_era5land_train.py

# Static fields (lsm, geopotential at 0.1°)
python download_era5land_static.py
```

### 3. NOAA ISD station data (for evaluation)

```bash
cd ../isd/
# Downloads isd-history.csv, filters Vietnam stations, saves vietnam_2025.parquet
python download_isd.py
cd ../data/
```

### 4. Combine ERA5-Land monthly files into yearly targets

De-accumulates hourly precipitation and saves `target/vn_target_{year}_de.nc` for 2016–2025.

```bash
python combine_era5land.py
```

### 5. Convert NetCDF to Zarr (faster I/O during training)

```bash
python convert_to_zarr.py
```

### 6. Compute normalization statistics

Run once on the 2016–2023 training years. Copy the printed values into `src/Dataset.py` under `normalize_rawdata_*` and `normalize_residual_*`.

```bash
python compute_normstats_land.py
```

---

## Pretrained Checkpoints

Trained weights for all four models ship with the repository:

| Model                 | Path                              | NFE |
| --------------------- | --------------------------------- | --: |
| UNet baseline         | `model_unet/unet.pt`              |   1 |
| EDM diffusion         | `model_diffusion/diffusion.pt`    |  99 |
| Flow Matching teacher | `model_fm/flowmatching.pt`        |  49 |
| Distill student       | `model_distill/distill.pt`        |   1 |

The inference scripts load weights from `model_final/`. To use the shipped checkpoints without retraining, copy them into that folder:

```bash
mkdir -p model_final
cp model_unet/unet.pt           model_final/
cp model_diffusion/diffusion.pt model_final/
cp model_fm/flowmatching.pt     model_final/
cp model_distill/distill.pt     model_final/
```

You can now skip ahead to [Save Truth and Predictions](#save-truth-and-predictions).

---

## Train the Models

All training scripts are in `src/` and should be **run from that folder**. Checkpoints are saved to `model_final/`.

### Step 1 - UNet baseline

```bash
cd src/
python TrainUnet.py
# Output: model_final/unet.pt
```

### Step 2 - Diffusion model (EDM)

```bash
python TrainDiffusion.py
# Output: model_final/diffusion.pt
```

### Step 3 - Flow Matching teacher

```bash
python TrainFlowMatching.py
# Output: model_final/flowmatching.pt
```

### Step 4 - Distill one-step student

Requires the trained Flow Matching teacher from Step 3.

```bash
python TrainDistill.py
# Output: model_final/distill.pt
```

Training progress is logged to TensorBoard:

```bash
tensorboard --logdir src/runs/
```

---

## Save Truth and Predictions

Scripts are in `inference/` and should be **run from that folder**.

### Save ground-truth ERA5-Land (test year)

```bash
cd inference/
python save_truth.py
# Output: truth_data/samples_2025-2026.nc
```

### Run all model predictions

Generates 30-member ensembles for Diffusion, Flow Matching, and Distill, plus single-run predictions for Bilinear and UNet.

```bash
python run_all_predictions.py
# Outputs per model, e.g.:
#   distill_sample_dir/samples{r}_2025-2026.nc   (r = 0..29)
#   unet_sample_dir/samples_2025-2026.nc
```

---

## Metrics and Evaluation

All evaluation scripts are in `inference/` and should be **run from that folder**.

### Deterministic MAE table

```bash
python plot_deterministic.py
```

### Ensemble CRPS table

```bash
python plot_crps.py
```

### Monthly CRPS plots

```bash
python plot_monthly_crps.py
# Output: plots/monthly_crps.png
```

### Power spectra and marginal PDF

```bash
python plot_powerspectra.py
# Output: plots/power_spectra_pdf.png
```

### Precipitation tail QQ plot

```bash
python plot_qq.py
# Output: plots/qq_plot_tp_tail.png
```

### Spatial snapshot (temperature, wind, dewpoint)

Edit `varname` at the top of the script to select the variable.

```bash
python plot_snapshot.py
# Output: plots/snapshot_{varname}_{date}.png
```

### Spatial precipitation snapshot

```bash
python plot_tp.py
# Output: plots/colorful_tp_{date}.png
```

![Precipitation snapshot - all models vs ERA5-Land truth (2025-09-28)](figures/colorful_tp_2025-09-28.png)

### Ensemble mean and spread

```bash
python plot_ensemble.py
# Output: plots/ensemble_{date}.png
```

### Spread-skill ratio and rank histogram

```bash
python plot_ssr_rank.py
```

### ISD station validation

Compares model predictions against NOAA ISD surface observations at land stations within the domain.

```bash
python validate_isd.py
```

### Physical constraint violations

Reports the rate at which each model violates d2m > t2m and tp < 0.

```bash
python check_physical_violations.py
```
