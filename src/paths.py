"""Data, checkpoint and output locations, the only place paths are defined.

Set CPFLOW_DATA to the folder that holds the data (default: data_store/ in the repository):
    export CPFLOW_DATA=/path/to/data
"""

import os

REPO      = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_ROOT = os.environ.get("CPFLOW_DATA", os.path.join(REPO, "data_store"))

ERA5_DIR     = os.path.join(DATA_ROOT, "full_data")      # vn_{year}.nc and .zarr (ERA5, 0.25°)
TARGET_DIR   = os.path.join(DATA_ROOT, "target")         # vn_target_{year}_de.nc/.zarr, land_static.nc
ERA5LAND_TMP = os.path.join(DATA_ROOT, "era5land_tmp")   # monthly ERA5-Land downloads
TRUTH_DIR    = os.path.join(DATA_ROOT, "truth_data")     # ERA5-Land reference of the test year
CACHE_DIR    = os.path.join(DATA_ROOT, "eval_cache")     # cached scores of the evaluation scripts
TMP_DIR      = os.path.join(DATA_ROOT, "tmp_fidelity")   # temporary members of the control-time sweep

MODEL_DIR  = os.path.join(REPO, "model_checkpoint")      # trained models
RUNS_DIR   = os.path.join(REPO, "runs")                  # training logs, curves, resumable states
PLOT_DIR   = os.path.join(REPO, "plots")
FIGURE_DIR = os.path.join(REPO, "figures")
ISD_DIR    = os.path.join(REPO, "isd")

# checkpoint file of every trained model in MODEL_DIR
CHECKPOINTS = {
    "unet":       "unet.pt",
    "edm":        "diffusion.pt",
    "fm":         "flowmatching.pt",
    "lambda0":    "student.pt",              # student without the CRPS term
    "lambda0.03": "student_crps0.03.pt",
    "lambda0.1":  "student_crps0.1.pt",
    "cpflow":     "student_crps0.3.pt",      # CP-Flow, lambda_CRPS = 0.3
}

# test-year samples of every model, one file per member
SAMPLES = {
    "bilinear":   os.path.join(DATA_ROOT, "linearinterpolation_sample_dir"),
    "unet":       os.path.join(DATA_ROOT, "unet_sample_dir"),
    "edm":        os.path.join(DATA_ROOT, "diffusion_sample_dir"),
    "fm":         os.path.join(DATA_ROOT, "flowmatching_sample_dir"),
    "lambda0":    os.path.join(DATA_ROOT, "distill_new_sample_dir"),
    "lambda0.03": os.path.join(DATA_ROOT, "distill_crps0.03_mcdrop_new_sample_dir"),
    "lambda0.1":  os.path.join(DATA_ROOT, "distill_crps0.1_mcdrop_new_sample_dir"),
    "cpflow":     os.path.join(DATA_ROOT, "distill_crps0.3_mcdrop_new_sample_dir"),
}

def checkpoint(name):
    """Full path of a trained model, e.g. checkpoint("cpflow")."""
    return os.path.join(MODEL_DIR, CHECKPOINTS[name])
