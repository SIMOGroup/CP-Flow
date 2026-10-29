# CP-Flow: Constraint-Preserving One-Step Flow for Multivariate Climate Downscaling

Reference implementation of **CP-Flow** (Constraint-Preserving Flow), a one-step probabilistic downscaling method for hourly ERA5 (0.25°) → ERA5-Land (0.1°) over Vietnam.

## Overview

CP-Flow is a two-stage pipeline:

1. **Flow-matching teacher.** A conditional flow-matching model learns to generate the ERA5-Land residual relative to bilinearly interpolated ERA5. It is sampled with a 25-step RK2 solver (49 network function evaluations, NFE).
2. **One-step student with a fair CRPS data term.** The teacher is distilled into a one-step student with the OFTSR trajectory scheme. A fair CRPS term scores two independent student samples against the ERA5-Land residual, so the student learns from the data rather than only from its teacher. Each ensemble member costs one NFE.

A constraint-preserving output parameterization reconstructs dewpoint from a predicted dewpoint depression and precipitation from a log-space residual. Every member therefore satisfies `d2m ≤ t2m` and `tp ≥ 0`.

**Task.** Five near-surface variables (t2m, u10, v10, d2m, tp) on a 200 × 200 grid covering 5.1–25.0°N, 100.1–120.0°E. Training uses 2016–2023, validation 2024 and testing all 8760 hours of 2025.

---

## Highlights

30-member ensembles over the 2025 test year on one NVIDIA H100:

| Model                 | NFE / member | Test-year time |
| --------------------- | -----------: | -------------: |
| EDM                   |           99 |        46.74 h |
| Flow-matching teacher |           49 |        22.83 h |
| **CP-Flow**           |        **1** |   **31.6 min** |

Area-weighted CRPS over land (K, m s⁻¹, mm h⁻¹; lower is better):

| Model                 |    t2m |    u10 |    v10 |    d2m |     tp |
| --------------------- | -----: | -----: | -----: | -----: | -----: |
| EDM                   | 0.4608 | 0.1601 | 0.1740 | 0.4380 | 0.0097 |
| Flow-matching teacher | 0.2306 | 0.1237 | 0.1255 | 0.2398 | 0.0094 |
| **CP-Flow**           | **0.2205** | **0.1207** | **0.1188** | **0.2328** | **0.0082** |

- CP-Flow is 43.3× faster than its teacher and 88.7× faster than EDM, while lowering the CRPS by 2.4–13.2% and 15.5–52.1%.
- Its members have the lowest or tied-lowest error in 38 of 42 seasonal distribution and extreme indices (VALUE).
- No member violates `d2m ≤ t2m` or `tp ≥ 0`.

---

## Repository Structure

```
CP-Flow/
├── data/            # ERA5 / ERA5-Land download, de-accumulation, Zarr conversion, normalization statistics
├── src/             # Dataset, shared U-Net backbone, training scripts and samplers
├── inference/       # Predictions (run_*), paper tables (compare_*, check_*) and figures (plot_*)
├── isd/             # NOAA ISD station download and the 2025 Vietnam subset
└── environment.yml  # Conda environment
```

Checkpoints (`model_final/`), plots (`plots/`) and training logs are generated locally and are not tracked.

---

## Requirements

Create the conda environment from the provided YAML file:

```bash
conda env create -f environment.yml
conda activate climatediffuse
```

Key dependencies: Python 3.10, PyTorch 2.2 with CUDA 12.1, xarray, zarr, cdsapi, cartopy.

A CDS API key is required to download ERA5 and ERA5-Land data. Follow the setup instructions at https://cds.climate.copernicus.eu/how-to-api.

### Data paths

The scripts use absolute paths under `/mnt/data/minhnn3/`. Replace them with your own data root:

```bash
grep -rn "/mnt/data/minhnn3" data src inference
```

The expected layout is:

```
<data_root>/
├── full_data/vn_{year}.zarr                    # ERA5, 0.25°
├── target/vn_target_{year}_de.zarr             # ERA5-Land, 0.1°, de-accumulated precipitation
├── target/land_static.nc                       # ERA5-Land land–sea mask and geopotential
├── truth_data/samples_2025-2026.nc             # written by inference/save_truth.py
├── <model>_sample_dir/samples{r}_2025-2026.nc  # written by inference/run_*.py
└── eval_cache/                                 # per-model score caches of the evaluation scripts
```

---

## Download Dataset

All data-preparation scripts live in the `data/` folder and should be **run from that folder**.

### 1. ERA5 coarse inputs (0.25°)

```bash
cd data/

# Dynamic fields (t2m, u10, v10, d2m, tp), 2016–2025
python download_era5_train.py

# Static fields (land–sea mask, geopotential)
python download_era5_static.py
```

### 2. ERA5-Land high-resolution targets (0.1°)

```bash
# Dynamic fields, 2016–2025, downloaded month by month into era5land_tmp/
python download_era5land_train.py

# Static fields (land–sea mask, geopotential at 0.1°), saved as land_static.nc
python download_era5land_static.py
```

Move `land_static.nc` into the `target/` directory of your data root.

### 3. Combine ERA5-Land monthly files into yearly targets

De-accumulates hourly precipitation and saves `target/vn_target_{year}_de.nc` for 2016–2025.

```bash
python combine_era5land.py
```

### 4. Convert NetCDF to Zarr (faster I/O during training)

```bash
python convert_to_zarr.py
```

### 5. Compute normalization statistics

Run once on the 2016–2023 training years. Copy the printed values into `src/Dataset.py` under `normalize_rawdata_*` and `normalize_residual_*`.

```bash
python compute_normstats_land.py
```

### 6. NOAA ISD station data (station evaluation)

The cleaned 2025 subset is included as `isd/vietnam_2025.parquet`. To download it again:

```bash
cd ../isd/
python download_isd.py
```

---

## Pretrained Checkpoints

The checkpoints (about 216 MB each) are too large for the git repository. Download them from the [Releases page](https://github.com/SIMOGroup/CP-Flow/releases) into a `model_final/` folder at the repository root:

| File                  | Model                                         | NFE | Used for                  |
| --------------------- | --------------------------------------------- | --: | ------------------------- |
| `unet.pt`             | U-Net                                         |   1 | Baseline                  |
| `diffusion.pt`        | EDM                                           |  99 | Baseline                  |
| `flowmatching.pt`     | Flow-matching teacher (FM)                    |  49 | Teacher and baseline      |
| `distill_crps0.1.pt`  | **CP-Flow** (λ_CRPS = 0.1)                    |   1 | Main model                |
| `distill.pt`          | Student without the CRPS term (λ_CRPS = 0)    |   1 | Ablation (Table II)       |
| `distill_crps0.03.pt` | Student with λ_CRPS = 0.03                    |   1 | Ablation (Table II)       |
| `distill_crps0.3.pt`  | Student with λ_CRPS = 0.3                     |   1 | Ablation (Table II)       |

With the checkpoints in place, skip ahead to [Generate Predictions](#generate-predictions).

---

## Train the Models

Run the training scripts **from the repository root**, so that checkpoints are saved to `model_final/`, where the inference scripts read them.

### Baselines and teacher

```bash
python src/TrainUnet.py          # model_final/unet.pt
python src/TrainDiffusion.py     # model_final/diffusion.pt
python src/TrainFlowMatching.py  # model_final/flowmatching.pt
```

### Student without the CRPS term

Requires the trained teacher.

```bash
python src/TrainDistill.py
cp model_final/distill_sp1.0_w1.0_0.1_0.015.pt model_final/distill.pt
```

### CP-Flow (student with the fair CRPS term)

Requires the trained teacher. The weight of the CRPS term is the `w_crps` argument of `main()` in `src/TrainDistillCrps.py` (default 0.1, selected on the 2024 validation year). The script keeps the EMA weights with the best validation CRPS.

```bash
python src/TrainDistillCrps.py
cp model_final/distill2_best_sp1.0_w1.0_0.1_0.015_crps0.1.pt model_final/distill_crps0.1.pt
```

For the ablation in Table II, set `w_crps` to 0.03 and 0.3 and copy the outputs to `distill_crps0.03.pt` and `distill_crps0.3.pt`.

TensorBoard logs are written to the `run_*` and `runs_*` folders of the working directory.

---

## Generate Predictions

Scripts are in `inference/` and should be **run from that folder**. Member `r` of every ensemble uses seed `r`.

```bash
cd inference/

# ERA5-Land of the test year, the reference for every evaluation script
python save_truth.py

# Bilinear ERA5 and U-Net (one member), EDM, FM and the student without the CRPS term (30 members),
# with the sampling time per hourly member
python run_all_predictions.py

# CRPS-trained students (λ_CRPS = 0.03, 0.1, 0.3), 30 members with dropout active at inference
python run_mcdropout.py
```

---

## Reproduce the Paper

Run from `inference/` after generating the predictions. Tables are printed to the console and figures are saved to `plots/`.

| Script                      | Reproduces                                                              |
| --------------------------- | ----------------------------------------------------------------------- |
| `compare_grid_scores.py`    | CRPS, member-wise MAE and SSR (Tables I and II)                         |
| `compare_cor.py`            | Anomaly correlation of the ensemble mean (Table I)                      |
| `compare_auc.py`            | AUC for `tp ≥ 1 mm/h` (Table I)                                         |
| `compare_seasonal_skill.py` | Seasonal CRPSS and BSS relative to bilinear ERA5 (Section IV-A)         |
| `compare_control_time.py`   | Control-time sweep of the student without the CRPS term (Section IV-B)  |
| `compare_value_indices.py`  | VALUE indices of individual members (Section IV-C)                      |
| `plot_bias_correlation.py`  | One-point correlation differences and mean \|Δρ\| (Fig. 1, Section IV-D) |
| `compare_stations.py`       | Station CRPS, MAE and bias at 205 ISD stations (Section IV-E)           |
| `check_constraints.py`      | Constraint violations with and without the ReLU (Section II-D)          |
| `plot_rank_histograms.py`   | Rank histograms of EDM, FM and CP-Flow                                  |

`compare_control_time.py` is set up for the 2024 validation sweep. For the λ_CRPS = 0 rows of Table II, set `year_start = 2025`, `year_end = 2026`, `stride = 1` and `mc_dropout = False` at the top of the script.
