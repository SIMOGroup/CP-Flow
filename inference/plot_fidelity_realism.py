""" Sweeps t_realism in {0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99} using the distilled
one-step student model and prints three per-variable metrics:
  - CRPS              (5-member ensemble — U-shaped; optimal t minimises it)
  - SSR               (Spread-Skill Ratio — want ≈ 1.0; < 1 = underdispersed)
  - High-freq PSD ratio (pred/truth at top-50% wavenumbers — want ≈ 1.0)

Run from the inference/ folder:
    python plot_fidelity_realism.py

Output: printed tables of CRPS, SSR, and high-freq PSD ratio per t_realism
"""

import gc
import os
import sys
import ctypes
import numpy as np
import xarray as xr
import torch
from functools import partial
from metrics import load_weights, crps as crps_fn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from Inference import *
from torch.utils.data.dataloader import DataLoader

year_start = 2025
year_end   = 2026
device     = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Device: {device}")

data_dir   = "/mnt/data/minhnn3/full_data/"
target_dir = "/mnt/data/minhnn3/target"
model_dir  = os.path.join(os.path.dirname(__file__), '..', 'model_final')
truth_dir  = "/mnt/data/minhnn3/truth_data/"

varnames        = ["t2m", "u10", "v10", "d2m", "tp"]
plot_varnames   = ["Temperature", "Zonal wind", "Merid. wind", "Dewpoint", "Precip."]
fidelity_values = [0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99]
n_ens_fr        = 30

dataset = UpscaleDatasetMeo(data_dir, target_dir, year_start=year_start, year_end=year_end,
                             constant_variables=["lsm", "z"])

truth_ds = xr.open_dataset(f"{truth_dir}/samples_{year_start}-{year_end}.nc",
                            engine="netcdf4")
truth = np.stack([truth_ds[v].to_numpy() for v in varnames]).astype(np.float32)  # (5, T, H, W)
truth[4] *= 1000.0   # tp: m → mm
lat = truth_ds["latitude"].values
truth_ds.close()

W_full = truth.shape[3]
area_weights = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, W_full))

def release_page_cache(fpath):
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        with open(fpath, "rb") as f:
            libc.posix_fadvise(f.fileno(), 0, 0, 4)
    except Exception:
        pass

def wavg(x5hw):
    """Area-weighted spatial mean, NaN-safe (skips ocean)."""
    return np.array([
        np.nansum(x5hw[i] * area_weights) /
        np.nansum(np.where(np.isnan(x5hw[i]), 0.0, area_weights))
        for i in range(5)
    ])

def highfreq_spectral_ratio(members, truth_arr, mmap_paths=None, high_k_frac=0.5, time_chunk=500):
    _, ntime, H, W = truth_arr.shape
    FX, FY  = np.meshgrid(np.fft.rfftfreq(W), np.fft.fftfreq(H))
    high_k  = np.sqrt(FX**2 + FY**2) >= high_k_frac * np.sqrt(FX**2 + FY**2).max()
    ocean2d = np.isnan(truth_arr[0, 0])   # (H, W) constant land-sea mask

    def _chunk_psd(data_thw):
        """Mean-over-time spatial PSD of a (ntime, H, W) array, computed in time chunks."""
        acc = np.zeros((H, W // 2 + 1), dtype=np.float64)
        for t0 in range(0, ntime, time_chunk):
            t1    = min(t0 + time_chunk, ntime)
            chunk = data_thw[t0:t1].astype(np.float64)       # (tc, H, W) float64
            chunk[:, ocean2d] = np.nan
            mean_t = np.nanmean(chunk, axis=(1, 2), keepdims=True)  # (tc, 1, 1)
            chunk  = np.where(ocean2d, mean_t, chunk)
            acc   += (np.abs(np.fft.rfft2(chunk, axes=(1, 2))) ** 2).sum(axis=0)
            del chunk
        return acc / ntime

    print("    [PSD] computing truth PSDs...", flush=True)
    truth_psd = np.stack([_chunk_psd(truth_arr[v]) for v in range(5)])   # (5, H, W//2+1)

    pred_psd_acc = np.zeros_like(truth_psd)
    n_mem = len(members)
    for idx, m in enumerate(members):
        print(f"    [PSD] member {idx+1}/{n_mem}...", flush=True)
        for v in range(5):
            pred_psd_acc[v] += _chunk_psd(m[v])
        if mmap_paths is not None:
            release_page_cache(mmap_paths[idx])
    pred_psd_acc /= n_mem

    print("    [PSD] done.", flush=True)
    return np.array([pred_psd_acc[v][high_k].mean() / (truth_psd[v][high_k].mean() + 1e-30)
                     for v in range(5)])

def run_inference(model, sample_fn, num_steps, seed=0, out=None):
    np.random.seed(seed); torch.manual_seed(seed)
    model.eval()
    ntime, nlat, nlon = truth.shape[1], truth.shape[2], truth.shape[3]
    pred = out if out is not None else np.zeros((5, ntime, nlat, nlon), dtype=np.float32)
    t = 0
    loader = DataLoader(dataset, batch_size=192, shuffle=False,
                        num_workers=4, pin_memory=True)
    n_batches = len(loader)
    for b, batch in enumerate(loader):
        _, _, predicted = sample_fn(batch, model, device, dataset, num_steps=num_steps)
        arr = predicted.detach().cpu().numpy()
        n_b = arr.shape[0]
        for i in range(5):
            pred[i, t:t + n_b] = arr[:, i]
        t += n_b
        if (b + 1) % 50 == 0 or (b + 1) == n_batches:
            print(f"    seed={seed}  batch {b+1}/{n_batches}", flush=True)
    pred[4] *= 1000.0   # tp: m → mm
    if out is None:
        return pred

def compute_crps_ssr(members, truth, mmap_paths=None, time_chunk=100, pixel_chunk=512):
    n_ens  = len(members)
    ntime  = truth.shape[1]
    nlat, nlon = truth.shape[2], truth.shape[3]
    n_pix  = nlat * nlon
    n_chunks = (ntime + time_chunk - 1) // time_chunk

    crps_acc   = np.zeros((5, n_pix),     dtype=np.float64)
    spread_acc = np.zeros((5, nlat, nlon), dtype=np.float64)
    sq_err_acc = np.zeros((5, nlat, nlon), dtype=np.float64)
    land_cnt   = np.zeros((5, nlat, nlon), dtype=np.float64)

    for chunk_idx, t0 in enumerate(range(0, ntime, time_chunk)):
        t1   = min(t0 + time_chunk, ntime)
        clen = t1 - t0
        print(f"    [CRPS/SSR] chunk {chunk_idx+1}/{n_chunks}  t={t0}:{t1}", flush=True)

        ens_c = np.empty((5, n_ens, clen, nlat, nlon), dtype=np.float32)
        for j, m in enumerate(members):
            ens_c[:, j] = m[:, t0:t1]                               # (5,N,clen,H,W)
        truth_c = truth[:, t0:t1]                                    # (5,clen,H,W)

        # Release page cache after copying into ens_c — prevents accumulation across chunks
        if mmap_paths is not None:
            for fpath in mmap_paths:
                release_page_cache(fpath)

        ens_mean_c = ens_c.mean(axis=1)                              # (5,clen,H,W)
        spread_acc += ens_c.std(axis=1, ddof=0).sum(axis=1)         # (5,H,W)

        for v in range(5):
            mask_v = ~np.isnan(truth_c[v])
            sq_err_acc[v] += np.where(
                mask_v, (ens_mean_c[v] - truth_c[v]) ** 2, 0.0).sum(axis=0)
            land_cnt[v] += mask_v.sum(axis=0).astype(np.float64)

            fe = ens_c[v].reshape(n_ens, clen, n_pix)    # (N, clen, P)
            ft = truth_c[v].reshape(clen, n_pix)          # (clen, P)
            for p0 in range(0, n_pix, pixel_chunk):
                p1 = min(p0 + pixel_chunk, n_pix)
                crps_acc[v, p0:p1] += crps_fn(ft[:, p0:p1], fe[:, :, p0:p1]) * clen

        del ens_c, ens_mean_c
        gc.collect()

    print("    [CRPS/SSR] finalising...", flush=True)
    crps_out = wavg((crps_acc / ntime).reshape(5, nlat, nlon))

    spread = spread_acc / ntime
    skill  = np.sqrt(np.where(land_cnt > 0, sq_err_acc / land_cnt.clip(min=1), np.nan))
    ssr_out = wavg(np.where(skill > 0, spread / skill, np.nan))

    print("    [CRPS/SSR] done.", flush=True)
    return crps_out, ssr_out

print("Loading distilled student model...")
student = FMPrecond((200, 200), 12, 5, label_dim=2).to(device)
load_weights(student, f"{model_dir}/distill.pt", device)

crps_fr = {}; ssr_fr = {}; spectral_fr = {}

tmp_dir = "/mnt/data/minhnn3/tmp_fidelity"
os.makedirs(tmp_dir, exist_ok=True)

for t_val in fidelity_values:
    print(f"\nt_realism={t_val}  ({n_ens_fr} members)...")

    # write each member to disk and close immediately.
    ntime, nlat, nlon = truth.shape[1], truth.shape[2], truth.shape[3]
    pred_shape = (5, ntime, nlat, nlon)
    mmap_paths = []
    for s in range(n_ens_fr):
        fpath = os.path.join(tmp_dir, f"t{t_val}_s{s}.dat")
        mm    = np.memmap(fpath, dtype=np.float32, mode="w+", shape=pred_shape)
        run_inference(student, partial(sample_distill, t_realism=t_val),
                      num_steps=None, seed=s, out=mm)
        mm.flush()
        del mm
        release_page_cache(fpath)  # free 7 GB page cache before next member
        gc.collect()
        torch.cuda.empty_cache()
        mmap_paths.append(fpath)

    # reopen all as read-only, pages only loaded on demand during metrics
    members = [np.memmap(p, dtype=np.float32, mode="r", shape=pred_shape)
               for p in mmap_paths]

    print("  computing metrics...")
    spectral_fr[t_val] = highfreq_spectral_ratio(members, truth_arr=truth,
                                                  mmap_paths=mmap_paths)

    crps_fr[t_val], ssr_fr[t_val] = compute_crps_ssr(members, truth,
                                                       mmap_paths=mmap_paths,
                                                       time_chunk=250)

    del members
    for fpath in mmap_paths:
        os.remove(fpath)
    gc.collect()
    torch.cuda.empty_cache()
    print(f"  CRPS:  {' '.join(f'{v:.4f}' for v in crps_fr[t_val])}")
    print(f"  SSR:   {' '.join(f'{v:.4f}' for v in ssr_fr[t_val])}")
    print(f"  PSD:   {' '.join(f'{v:.4f}' for v in spectral_fr[t_val])}")

# summary tables
cw = 14   # column width
hdr = f"{'t_real':<8}" + "".join(f"{v:>{cw}}" for v in plot_varnames)
sep = "-" * len(hdr)

def print_table(title, note, data_dict):
    print(f"\n{'='*len(hdr)}")
    print(f"{title}  ({note})")
    print(sep); print(hdr); print(sep)
    for t_val in fidelity_values:
        print(f"{t_val:<8.2f}" + "".join(f"{v:{cw}.4f}" for v in data_dict[t_val]))

print_table("CRPS",             "lower is better; optimal t minimises this", crps_fr)
print_table("SSR",              "Spread-Skill Ratio; want ≈ 1.0, < 1 = underdispersed", ssr_fr)
print_table("High-freq PSD ratio", "pred/truth; want ≈ 1.0, < 1 = too smooth", spectral_fr)

# optimal t per metric per variable
t_arr   = np.array(fidelity_values)
c_arr   = np.array([[crps_fr[t][v]     for t in fidelity_values] for v in range(5)])  # (5, n_t)
s_arr   = np.array([[ssr_fr[t][v]      for t in fidelity_values] for v in range(5)])
p_arr   = np.array([[spectral_fr[t][v] for t in fidelity_values] for v in range(5)])

print("Optimal t_realism per metric")
print(sep)
print(f"{'Metric':<12}" + "".join(f"{v:>{cw}}" for v in plot_varnames))
print(sep)
print(f"{'CRPS↓':<12}" + "".join(f"{t_arr[np.argmin(c_arr[v])]:>{cw}.2f}"           for v in range(5)))
print(f"{'SSR≈1':<12}" + "".join(f"{t_arr[np.argmin(np.abs(s_arr[v]-1))]:>{cw}.2f}" for v in range(5)))
print(f"{'PSD≈1':<12}" + "".join(f"{t_arr[np.argmin(np.abs(p_arr[v]-1))]:>{cw}.2f}" for v in range(5)))
