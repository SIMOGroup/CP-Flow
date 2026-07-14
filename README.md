# CP-Flow: Physical-Constraint Flow Matching for Statistical Downscaling

## Overview

CP-Flow is a statistical downscaling framework that learns to map coarse ERA5 reanalysis (0.25°) to high-resolution ERA5-Land fields (0.1°) over Vietnam and the surrounding seas. The framework trains a **rectified flow-matching teacher** and distills it into a **one-step student** that produces sharp, probabilistic predictions at inference time.

Three key design choices distinguish CP-Flow:
- **Conditional flow matching** - a linear interpolation between scaled Gaussian noise and the fine-resolution residual trains the teacher with an ℓ1 velocity loss.
- **Consistency distillation** - the student is trained with three loss terms (L_distil, L_align, L_BC) so a single neural-network evaluation is sufficient at test time.
- **Hard physical constraints** - the dewpoint depression gap and log-precipitation are reparameterised in the residual space, making it structurally impossible for the model to violate d2m > t2m or tp < 0.

Five surface variables are downscaled jointly: 2 m temperature (t2m), 10 m zonal wind (u10), 10 m meridional wind (v10), 2 m dewpoint temperature (d2m), and total precipitation (tp). Models are trained on 2016–2023, validated on 2024, and evaluated on the full 2025 test year.

![CP-Flow framework](figures/framework.png)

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

![Data pipeline — ERA5 inputs, static fields, ERA5-Land target, and residual](figures/datamodels.png)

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

![Precipitation snapshot — all models vs ERA5-Land truth (2025-09-28)](figures/colorful_tp_2025-09-28.png)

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
