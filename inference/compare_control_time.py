"""Control-time sweep of the one-step student: area-weighted land CRPS and SSR for
each t, with the t that minimises the CRPS and the t with SSR closest to 1.

Settings below are the validation sweep of Section IV-B (student without the
CRPS term, 2024, every third hour, MC dropout on). For the lambda_CRPS = 0 rows
of Table II use year 2025, stride 1 and mc_dropout = False.

Run from the inference/ folder:
    python compare_control_time.py

Output: printed tables of CRPS and SSR per t
"""

import ctypes
import gc
import os
import sys
from functools import partial
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from metrics import load_weights, crps as crps_fn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from Inference import *

year_start = 2024
year_end   = 2025
stride     = 3       # every stride-th hour
mc_dropout = True    # dropout on at inference
ckpt       = "distill.pt"
t_values   = [0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99]
n_ens      = 30      # members per t (seeds 0..n_ens-1)

data_dir   = "/mnt/data/minhnn3/full_data/"
target_dir = "/mnt/data/minhnn3/target"
tmp_dir    = "/mnt/data/minhnn3/tmp_fidelity"
model_dir  = os.path.join(os.path.dirname(__file__), '..', 'model_final')
device     = 'cuda' if torch.cuda.is_available() else 'cpu'

plot_varnames = ["Temperature", "Zonal wind", "Merid. wind", "Dewpoint", "Precip."]

dataset = UpscaleDatasetMeo(data_dir, target_dir, year_start=year_start, year_end=year_end,
                            constant_variables=["lsm", "z"])
subset  = Subset(dataset, list(range(0, dataset.ntime, stride)))
print(f"{len(subset)} hours of {year_start} (stride {stride}), {ckpt}, MC dropout: {mc_dropout}")

# truth from the dataset (ERA5-Land, NaN over the ocean)
truth = np.concatenate([b["fine"].numpy() for b in
                        DataLoader(subset, batch_size=192, shuffle=False, num_workers=4)])
truth = truth.transpose(1, 0, 2, 3).astype(np.float32)   # (5, T, H, W)
truth[4] *= 1000.0                                        # tp: m → mm
ntime, nlat, nlon = truth.shape[1:]
area_weights = np.cos(np.deg2rad(dataset.lat.values))[:, None] * np.ones((1, nlon))

def release_page_cache(fpath):
    """Drop a file from the OS page cache (Linux), so memmaps do not fill the RAM."""
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        with open(fpath, "rb") as f:
            libc.posix_fadvise(f.fileno(), 0, 0, 4)
    except Exception:
        pass

def wavg(x5hw):
    """Area-weighted mean over land (NaN = ocean). Returns (5,)."""
    return np.array([np.nansum(x5hw[i] * area_weights) /
                     np.nansum(np.where(np.isnan(x5hw[i]), 0.0, area_weights))
                     for i in range(5)])

def sample_member(model, sample_fn, seed, out):
    """One member over the subset, written into out: (5, T, H, W); tp in mm."""
    np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed(seed)
    # train() only switches dropout on: no BatchNorm, and sampling runs under no_grad
    model.train() if mc_dropout else model.eval()
    t = 0
    for batch in DataLoader(subset, batch_size=192, shuffle=False, num_workers=4, pin_memory=True):
        _, _, predicted = sample_fn(batch, model, device, dataset, num_steps=None)
        arr = predicted.detach().cpu().numpy()
        out[:, t:t + arr.shape[0]] = arr.transpose(1, 0, 2, 3)
        t += arr.shape[0]
    out[4] *= 1000.0

def crps_ssr(members, paths, time_chunk=250, pixel_chunk=512):
    """Area-weighted CRPS and SSR of the members, each (5,)."""
    n_pix      = nlat * nlon
    crps_acc   = np.zeros((5, n_pix))
    spread_acc = np.zeros((5, nlat, nlon))
    sq_err_acc = np.zeros((5, nlat, nlon))
    land_cnt   = np.zeros((5, nlat, nlon))
    for t0 in range(0, ntime, time_chunk):
        t1   = min(t0 + time_chunk, ntime)
        clen = t1 - t0
        ens  = np.stack([m[:, t0:t1] for m in members], axis=1)   # (5, N, clen, H, W)
        for p in paths:
            release_page_cache(p)
        truth_c = truth[:, t0:t1]
        spread_acc += ens.std(axis=1).sum(axis=1)
        ens_mean = ens.mean(axis=1)
        for v in range(5):
            land = ~np.isnan(truth_c[v])
            sq_err_acc[v] += np.where(land, (ens_mean[v] - truth_c[v]) ** 2, 0.0).sum(axis=0)
            land_cnt[v]   += land.sum(axis=0)
            fe = ens[v].reshape(len(members), clen, n_pix)
            ft = truth_c[v].reshape(clen, n_pix)
            for p0 in range(0, n_pix, pixel_chunk):
                crps_acc[v, p0:p0 + pixel_chunk] += crps_fn(ft[:, p0:p0 + pixel_chunk],
                                                            fe[:, :, p0:p0 + pixel_chunk]) * clen
        del ens, ens_mean
        gc.collect()

    skill = np.sqrt(np.where(land_cnt > 0, sq_err_acc / land_cnt.clip(min=1), np.nan))
    ssr   = np.where(skill > 0, (spread_acc / ntime) / skill, np.nan)
    return wavg((crps_acc / ntime).reshape(5, nlat, nlon)), wavg(ssr)

student = FMPrecond((200, 200), 12, 5, label_dim=2).to(device)
load_weights(student, f"{model_dir}/{ckpt}", device)
os.makedirs(tmp_dir, exist_ok=True)

crps_t, ssr_t = {}, {}
for t_val in t_values:
    print(f"\nt = {t_val} ({n_ens} members) ...", flush=True)
    # each member goes to a memmap on disk, so 30 members fit in memory
    paths = []
    for s in range(n_ens):
        fpath = os.path.join(tmp_dir, f"t{t_val}_s{s}.dat")
        mm = np.memmap(fpath, dtype=np.float32, mode="w+", shape=truth.shape)
        sample_member(student, partial(sample_distill, t_realism=t_val), s, mm)
        mm.flush()
        del mm
        release_page_cache(fpath)
        torch.cuda.empty_cache()
        paths.append(fpath)

    members = [np.memmap(p, dtype=np.float32, mode="r", shape=truth.shape) for p in paths]
    crps_t[t_val], ssr_t[t_val] = crps_ssr(members, paths)
    print("  CRPS: " + " ".join(f"{x:.7f}" for x in crps_t[t_val]))
    print("  SSR:  " + " ".join(f"{x:.7f}" for x in ssr_t[t_val]), flush=True)
    del members
    for p in paths:
        os.remove(p)
    gc.collect()

head = f"{'t':<8}" + "".join(f"{v:>14}" for v in plot_varnames)
for title, data in (("CRPS", crps_t), ("SSR", ssr_t)):
    print(f"\n=== {title}, area-weighted mean over land, {year_start} ===")
    print(head)
    for t_val in t_values:
        print(f"{t_val:<8.2f}" + "".join(f"{x:>14.7f}" for x in data[t_val]))

c = np.array([crps_t[t] for t in t_values])     # (n_t, 5)
s = np.array([ssr_t[t] for t in t_values])
print("\n=== Optimal t ===")
print(f"{'':<8}" + "".join(f"{v:>14}" for v in plot_varnames))
print(f"{'CRPS':<8}" + "".join(f"{t_values[i]:>14.2f}" for i in c.argmin(axis=0)))
print(f"{'SSR~1':<8}" + "".join(f"{t_values[i]:>14.2f}" for i in np.abs(s - 1).argmin(axis=0)))
