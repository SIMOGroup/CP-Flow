import sys
import os
import time
from functools import partial
import xarray as xr
import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from Inference import (sample_unet, sample_model_EDS,
                       sample_flowmatching, sample_distill)
from Network import UNet, EDMPrecond, FMPrecond
from metrics import load_weights
from Dataset import UpscaleDatasetMeo

year_start = 2025
year_end   = 2026
rng_start  = 0
rng_end    = 30
t_realism  = 0.99

era5_dir    = "/mnt/data/minhnn3/full_data"
target_dir  = "/mnt/data/minhnn3/target"
output_base = "/mnt/data/minhnn3/"
model_dir   = os.path.join(os.path.dirname(__file__), '..', 'model_final')

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Device: {device}")

models = [
    {"name": "linearinterpolation", "display": "Bilinear",      "rngs": [""]},
    {"name": "unet",                "display": "UNet",          "rngs": [""]},
    {"name": "diffusion",           "display": "Diffusion",     "rngs": range(rng_start, rng_end)},
    {"name": "flowmatching",        "display": "Flow Matching", "rngs": range(rng_start, rng_end)},
    {"name": "distill",             "display": "Distill",       "rngs": range(rng_start, rng_end)},
]

print("\nLoading test dataset...")
dataset_test = UpscaleDatasetMeo(
    era5_dir, target_dir,
    year_start=year_start, year_end=year_end,
    constant_variables=["lsm", "z"])
ntime = dataset_test.ntime
nlat  = dataset_test.nlat
nlon  = dataset_test.nlon
lat   = dataset_test.lat.values
lon   = dataset_test.lon.values
print(f"Test set: {ntime} timesteps, {nlat}x{nlon}")

all_times = []
for y in range(year_start, year_end):
    ds_meta = xr.open_zarr(f"{target_dir}/vn_target_{y}_de.zarr")
    all_times.append(ds_meta.valid_time.values)
    ds_meta.close()
times_pd = pd.DatetimeIndex(np.concatenate(all_times))

varnames = ["t2m", "u10", "v10", "d2m", "tp"]
timing_summary = {}

for cfg in models:
    modelname = cfg["name"]
    display   = cfg["display"]
    rngs      = cfg["rngs"]
    print(f"\nModel: {display}")

    save_dir = f"{output_base}{modelname}_sample_dir/"
    os.makedirs(save_dir, exist_ok=True)

    if modelname == "linearinterpolation":
        def sample_function(test_batch, model, device, dataset, num_steps=None):
            coarse, fine = test_batch["coarse"], test_batch["fine"]
            return coarse, fine, coarse
        model     = None
        num_steps = None

    elif modelname == "unet":
        model = UNet((200, 200), 7, 5, label_dim=2, use_diffuse=False).to(device)
        load_weights(model, f"{model_dir}/unet.pt", device)
        sample_function = lambda b, m, d, ds, num_steps=None: sample_unet(b, m, d, ds)
        num_steps = None

    elif modelname == "diffusion":
        model = EDMPrecond((200, 200), 12, 5, label_dim=2).to(device)
        load_weights(model, f"{model_dir}/diffusion.pt", device)
        sample_function = sample_model_EDS
        num_steps = 50

    elif modelname == "flowmatching":
        model = FMPrecond((200, 200), 12, 5, label_dim=2).to(device)
        load_weights(model, f"{model_dir}/flowmatching.pt", device)
        sample_function = sample_flowmatching
        num_steps = 25

    elif modelname == "distill":
        model = FMPrecond((200, 200), 12, 5, label_dim=2).to(device)
        load_weights(model, f"{model_dir}/distill.pt", device)
        sample_function = partial(sample_distill, t_realism=t_realism)
        num_steps = None

    if model is not None:
        model.eval()

    model_times = []

    for rng in rngs:
        if rng != "":
            np.random.seed(seed=rng)
            torch.manual_seed(rng)
            torch.cuda.manual_seed(rng)

        dataloader = DataLoader(dataset_test, batch_size=192,
                                shuffle=False, num_workers=4,
                                pin_memory=(device == 'cuda'))

        out = {v: np.zeros((ntime, nlat, nlon), dtype=np.float32)
               for v in varnames}

        t              = 0
        total_samples  = 0
        sampling_times = []

        for test_batch in dataloader:
            if device == 'cuda':
                torch.cuda.synchronize()
            t_start = time.perf_counter()

            coarse, fine, predicted = sample_function(
                test_batch, model, device, dataset_test, num_steps=num_steps)

            if device == 'cuda':
                torch.cuda.synchronize()
            sampling_times.append(time.perf_counter() - t_start)

            arr     = predicted.detach().cpu().numpy()
            n_batch = arr.shape[0]
            total_samples += n_batch

            for vi, v in enumerate(varnames):
                out[v][t:t + n_batch] = arr[:, vi]
            t += n_batch

        total_time    = sum(sampling_times)
        ms_per_sample = total_time / total_samples * 1000
        model_times.append(ms_per_sample)
        print(f"  [rng={rng}] {total_time:.1f}s | {ms_per_sample:.3f} ms/sample | "
              f"{total_samples / total_time:.1f} samples/s")

        ds = xr.Dataset(
            {v: (["valid_time", "latitude", "longitude"], out[v])
             for v in varnames},
            coords={"valid_time": times_pd,
                    "latitude":   lat,
                    "longitude":  lon})

        encoding = {v: {"zlib": True, "complevel": 4} for v in varnames}
        save_filename = f"{save_dir}samples{rng}_{year_start}-{year_end}.nc"
        ds.to_netcdf(save_filename, encoding=encoding)
        print(f"  Saved: {save_filename}")

    timing_summary[display] = np.mean(model_times)

    if model is not None:
        del model
        torch.cuda.empty_cache()

print("\n  Sampling time summary (mean ms/sample across ensemble members)")
for name, ms in timing_summary.items():
    print(f"  {name:<32} {ms:8.3f} ms/sample")
print("\nAll predictions saved.")
