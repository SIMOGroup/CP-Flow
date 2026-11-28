"""Test-year ensembles of the retrained one-step students: the student without the CRPS
term (dropout off) and the CRPS-trained students lambda_CRPS = 0.03, 0.1, 0.3 (dropout on
at inference, so members differ in source noise and dropout mask).

Member r uses seed r; existing member files are skipped, so a run can be resumed.
Prints the sampling time per hourly member and its mean per checkpoint.

Run from the inference/ folder:
    python run_students.py

Output: <save_dir>/samples{r}_2025-2026.nc for every checkpoint
"""

import os
import sys
import time
from functools import partial
import numpy as np
import pandas as pd
import torch
import xarray as xr
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from paths import SAMPLES, ERA5_DIR, TARGET_DIR, checkpoint
from Inference import sample_distill
from Network import FMPrecond
from Dataset import UpscaleDatasetMeo
from metrics import load_weights

year_start = 2025
year_end   = 2026
n_ens      = 30
t_realism  = 0.99
batch_size = 192

era5_dir   = ERA5_DIR
target_dir = TARGET_DIR

# model in src/paths.py → (sample dir, dropout at inference)
runs = {
    "lambda0":    (SAMPLES["lambda0"], False),     # student without the CRPS term
    "lambda0.03": (SAMPLES["lambda0.03"], True),
    "lambda0.1":  (SAMPLES["lambda0.1"], True),
    "cpflow":     (SAMPLES["cpflow"], True),       # CP-Flow, lambda_CRPS = 0.3
}

varnames = ["t2m", "u10", "v10", "d2m", "tp"]
tag      = f"{year_start}-{year_end}"
device   = 'cuda' if torch.cuda.is_available() else 'cpu'

dataset = UpscaleDatasetMeo(era5_dir, target_dir, year_start=year_start, year_end=year_end,
                            constant_variables=["lsm", "z"])
times = pd.DatetimeIndex(np.concatenate(
    [xr.open_zarr(f"{target_dir}/vn_target_{y}_de.zarr").valid_time.values
     for y in range(year_start, year_end)]))
lat, lon = dataset.lat.values, dataset.lon.values
sample_fn = partial(sample_distill, t_realism=t_realism)

timing = {}
for ckpt, (save_dir, mc_dropout) in runs.items():
    print(f"\n{checkpoint(ckpt)} → {save_dir} (dropout at inference: {mc_dropout})")
    model = FMPrecond((200, 200), 12, 5, label_dim=2).to(device)
    load_weights(model, checkpoint(ckpt), device)
    # train() only switches dropout on: no BatchNorm, and sampling runs under no_grad
    model.train() if mc_dropout else model.eval()
    os.makedirs(save_dir, exist_ok=True)

    ms = []
    for r in range(n_ens):
        save_path = f"{save_dir}/samples{r}_{tag}.nc"
        if os.path.exists(save_path):
            print(f"  [rng={r}] exists, skipping")
            continue
        np.random.seed(seed=r)
        torch.manual_seed(r)
        torch.cuda.manual_seed(r)

        out = {v: np.zeros((dataset.ntime, dataset.nlat, dataset.nlon), dtype=np.float32)
               for v in varnames}
        t, elapsed = 0, 0.0
        for batch in DataLoader(dataset, batch_size=batch_size, shuffle=False,
                                num_workers=4, pin_memory=(device == 'cuda')):
            if device == 'cuda':
                torch.cuda.synchronize()
            tic = time.perf_counter()
            _, _, predicted = sample_fn(batch, model, device, dataset)
            if device == 'cuda':
                torch.cuda.synchronize()
            elapsed += time.perf_counter() - tic

            arr = predicted.detach().cpu().numpy()
            for vi, v in enumerate(varnames):
                out[v][t:t + arr.shape[0]] = arr[:, vi]
            t += arr.shape[0]

        ds = xr.Dataset({v: (["valid_time", "latitude", "longitude"], out[v]) for v in varnames},
                        coords={"valid_time": times, "latitude": lat, "longitude": lon})
        ds.to_netcdf(save_path, encoding={v: {"zlib": True, "complevel": 4} for v in varnames})
        ms.append(elapsed / t * 1000)
        print(f"  [rng={r}] {ms[-1]:.3f} ms/sample | saved {save_path}")

    if ms:
        timing[ckpt] = np.mean(ms)
    del model
    torch.cuda.empty_cache()

print("\n=== Sampling time per hourly member (mean over the members generated in this run) ===")
for ckpt, t in timing.items():
    print(f"{ckpt:<22}{t:>10.3f} ms")
