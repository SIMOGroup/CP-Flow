import os
import zarr
import numpy as np
import torch
import torchvision
import xarray as xr
import matplotlib.pyplot as plt
import cartopy.crs as ccrs

class UpscaleDatasetMeo(torch.utils.data.Dataset):
    """ERA5 0.25° → ERA5-Land 0.1°. Static fields loaded from ERA5-Land 0.1° (native resolution)."""
    def __init__(self,
            era5_dir,
            target_dir,
            out_shape=(200, 200),
            year_start=2016,
            year_end=2024,
            normalize_rawdata_mean =torch.Tensor([298.91788, -1.0623668, -0.4151371, 295.1844, 0.14163452]),
            normalize_rawdata_std  =torch.Tensor([4.3240056, 3.749077, 3.8658752, 4.478124, 0.2860624]),
            normalize_residual_mean=torch.Tensor([-0.7859942, 0.0514167, -0.0006253424, 0.006921525, 0.0012931031]),
            normalize_residual_std =torch.Tensor([1.2640865, 0.47864556, 0.48703134, 1.3262407, 0.07847721]),
            constant_variables=["lsm", "z"],
            constant_variables_filename="land_static.nc"):

        self.varnames  = ["t2m", "u10", "v10", "d2m", "tp"]
        self.n_var     = len(self.varnames)
        self.out_shape = out_shape

        # ERA5 zarr stores (0.25°, 80x80)
        print("Opening ERA5 zarr stores (0.25°→0.1°)...")
        self._era5_stores = []
        self._era5_sizes  = []
        for y in range(year_start, year_end):
            zp = f"{era5_dir}/vn_{y}.zarr"
            if not os.path.exists(zp):
                raise FileNotFoundError(
                    f"ERA5 zarr not found: {zp}\n"
                    f"Run: python data/convert_to_zarr.py")
            z = zarr.open(zp, mode='r')
            self._era5_stores.append(z)
            self._era5_sizes.append(z['t2m'].shape[0])

        # ERA5-Land zarr stores (0.1°, 200x200)
        print("Opening ERA5-Land zarr stores...")
        self._land_stores = []
        self._land_sizes  = []
        for y in range(year_start, year_end):
            zp = f"{target_dir}/vn_target_{y}_de.zarr"
            if not os.path.exists(zp):
                raise FileNotFoundError(
                    f"ERA5-Land zarr not found: {zp}\n"
                    f"Run: python data/convert_to_zarr.py")
            z = zarr.open(zp, mode='r')
            self._land_stores.append(z)
            self._land_sizes.append(z['t2m'].shape[0])

        assert self._era5_sizes == self._land_sizes, \
            "ERA5 and ERA5-Land have different timestep counts per year"

        self._cumul = np.cumsum([0] + self._land_sizes)
        self.ntime  = int(self._cumul[-1])

        # grid metadata from ERA5-Land
        ds0 = xr.open_zarr(f"{target_dir}/vn_target_{year_start}_de.zarr")
        self.lon   = ds0.longitude
        self.lat   = ds0.latitude
        self.H = self.nlat = len(self.lat)
        self.W = self.nlon = len(self.lon)
        assert (self.H, self.W) == out_shape, \
            f"Expected {out_shape}, got ({self.H},{self.W})"

        # time embeddings
        all_times = []
        for y in range(year_start, year_end):
            dsy = xr.open_zarr(f"{target_dir}/vn_target_{y}_de.zarr")
            all_times.append(dsy.valid_time.values)
            dsy.close()
        import pandas as pd
        times = pd.DatetimeIndex(np.concatenate(all_times))
        doy   = times.dayofyear - 1
        self.year_norm = torch.from_numpy(((times.year.to_numpy() - 2021.) / 100.).astype(np.float32))
        self.doy_norm  = torch.from_numpy((doy.to_numpy() / 365.).astype(np.float32))
        self.hour_norm = torch.from_numpy((times.hour.to_numpy() / 24.).astype(np.float32))
        ds0.close()

        print(f"ERA5-Land grid : {self.H} x {self.W}")
        print(f"Total timesteps: {self.ntime}")

        # only upsample: ERA5 0.25° (80x80) → 0.1° (200x200)
        self._interp = torchvision.transforms.Resize(
            out_shape,
            interpolation=torchvision.transforms.InterpolationMode.BILINEAR,
            antialias=True)

        # normalization constants
        self._raw_mean = normalize_rawdata_mean.reshape(-1, 1, 1)
        self._raw_std  = normalize_rawdata_std.reshape(-1, 1, 1)
        self._res_mean = normalize_residual_mean.reshape(-1, 1, 1)
        self._res_std  = normalize_residual_std.reshape(-1, 1, 1)
        self.normalize_rawdata_mean  = normalize_rawdata_mean
        self.normalize_rawdata_std   = normalize_rawdata_std
        self.normalize_residual_mean = normalize_residual_mean
        self.normalize_residual_std  = normalize_residual_std
        self.inverse_normalize_residual = \
            lambda r: r * normalize_residual_std.reshape(1, -1, 1, 1) \
                        + normalize_residual_mean.reshape(1, -1, 1, 1)

        # land mask
        print("Computing land mask...")
        t2m0 = torch.from_numpy(
            self._land_stores[0]['t2m'][0].astype(np.float32))
        self.land_mask = ~torch.isnan(t2m0)

        # static variables from ERA5-Land 0.1° (target_dir/land_static.nc), native resolution
        if constant_variables is not None:
            print("Loading ERA5-Land 0.1° static variables...")
            ds_const = xr.open_dataset(
                f"{target_dir}/{constant_variables_filename}", engine="netcdf4")
            static_raw = torch.zeros(
                (len(constant_variables), len(ds_const.latitude), len(ds_const.longitude)),
                dtype=torch.float)
            for i, cvar in enumerate(constant_variables):
                cv = ds_const[cvar]
                if cvar != "lsm":
                    weights  = np.cos(np.radians(ds_const.latitude))
                    wv       = cv.weighted(weights)
                    mean_var = float(wv.mean())
                    std_var  = float(np.sqrt(float(wv.var())))
                    cv = (cv - mean_var) / std_var
                static_raw[i] = torch.from_numpy(cv.squeeze().to_numpy()).float()
            ds_const.close()
            self.static_vars = static_raw  # (n_static, 200, 200) — already at 0.1°
        else:
            self.static_vars = None

        self.vmin = normalize_rawdata_mean - 2 * normalize_rawdata_std
        self.vmax = normalize_rawdata_mean + 2 * normalize_rawdata_std
        self.vmin[4] = 0.0; self.vmax[4] = 3e-3

        n_static = len(constant_variables) if constant_variables else 0
        print(f"Dataset initialized (0.25 deg to 0.1 deg). "
              f"ntime={self.ntime}, grid={self.H}x{self.W}, "
              f"condition channels={5+n_static}")

    def _loc(self, index):
        file_idx  = int(np.searchsorted(self._cumul[1:], index, side='right'))
        local_idx = index - int(self._cumul[file_idx])
        return file_idx, local_idx
    
    def __len__(self):
        return self.ntime

    def __getitem__(self, index):
        fi, li = self._loc(index)

        def _read(store, var):
            return torch.from_numpy(store[var][li].astype(np.float32))

        # ERA5-Land fine target (200x200)
        t2m_f = _read(self._land_stores[fi], 't2m')
        u10_f = _read(self._land_stores[fi], 'u10')
        v10_f = _read(self._land_stores[fi], 'v10')
        d2m_f = _read(self._land_stores[fi], 'd2m')
        tp_f  = _read(self._land_stores[fi], 'tp')

        # ERA5 0.25° coarse input (80x80)
        t2m_e = _read(self._era5_stores[fi], 't2m')
        u10_e = _read(self._era5_stores[fi], 'u10')
        v10_e = _read(self._era5_stores[fi], 'v10')
        d2m_e = _read(self._era5_stores[fi], 'd2m')
        tp_e  = _read(self._era5_stores[fi], 'tp')

        # ERA5-Land in log-space for tp
        tp_log_f = torch.log1p(tp_f.clamp(min=0) * 1000.0)
        fine_log  = torch.stack((t2m_f, u10_f, v10_f, d2m_f, tp_log_f))  # (5,200,200)
        fine_phys = torch.stack((t2m_f, u10_f, v10_f, d2m_f, tp_f))

        # ERA5 0.25°: upsample directly to 200x200 (no coarsening)
        tp_log_e = torch.log1p(tp_e.clamp(min=0) * 1000.0)
        era5_log = torch.stack((t2m_e, u10_e, v10_e, d2m_e, tp_log_e))   # (5,80,80)
        coarse_log  = self._interp(era5_log.unsqueeze(0)).squeeze(0)       # (5,200,200)
        coarse_phys = coarse_log.clone()
        coarse_phys[4] = coarse_log[4].expm1() / 1000.0

        # fill NaN (ocean) with coarse values → residual = 0 over ocean
        ocean = torch.isnan(fine_log)
        fine_log = torch.where(ocean, coarse_log, fine_log)

        # residual + gap reparameterisation for d2m
        residual   = fine_log - coarse_log
        gap_fine   = fine_log[0] - fine_log[3]
        gap_coarse = coarse_log[0] - coarse_log[3]
        residual   = residual.clone()
        residual[3] = gap_fine - gap_coarse

        # normalize
        inp_norm = (coarse_log - self._raw_mean) / self._raw_std   # (5,H,W)
        tgt_norm = (residual   - self._res_mean) / self._res_std   # (5,H,W)

        if self.static_vars is not None:
            inp_norm = torch.cat([inp_norm, self.static_vars], dim=0)  # (7,H,W)

        return {
            "inputs":    inp_norm,
            "targets":   tgt_norm,
            "fine":      fine_phys,
            "coarse":    coarse_phys,
            "year":      self.year_norm[index],
            "doy":       self.doy_norm[index],
            "hour":      self.hour_norm[index],
            "land_mask": self.land_mask,
        }

    def residual_to_fine_image(self, residual, coarse_image):
        inv_res = (residual * self._res_std.squeeze(0) +
                   self._res_mean.squeeze(0))
        result  = coarse_image.clone()
        result[:, :3] = coarse_image[:, :3] + inv_res[:, :3]
        coarse_gap = coarse_image[:, 0] - coarse_image[:, 3]
        fine_gap   = coarse_gap + inv_res[:, 3]
        result[:, 3] = result[:, 0] - fine_gap.clamp(min=0)
        coarse_tp_log = torch.log1p(coarse_image[:, 4:5] * 1000.0)
        fine_tp_log   = coarse_tp_log + inv_res[:, 4:5]
        result[:, 4:5] = fine_tp_log.expm1().clamp(min=0) / 1000.0
        return result

    def plot_fine(self, image_fine, ax, vmin=None, vmax=None):
        plt.sca(ax); ax.coastlines()
        plt.pcolormesh(self.lon, self.lat, image_fine,
                       vmin=vmin, vmax=vmax, shading='nearest')

    def plot_batch(self, coarse_image, fine_image, fine_image_pred, N=3):
        fig, axs = plt.subplots(self.n_var * N, 3, figsize=(8, N * 5),
                                subplot_kw={'projection': ccrs.PlateCarree()})
        for j in range(N):
            for i in range(self.n_var):
                row = j * self.n_var + i
                self.plot_fine(coarse_image[j, i], axs[row, 0],
                               vmin=self.vmin[i].item(), vmax=self.vmax[i].item())
                self.plot_fine(fine_image_pred[j, i], axs[row, 1],
                               vmin=self.vmin[i].item(), vmax=self.vmax[i].item())
                self.plot_fine(fine_image[j, i], axs[row, 2],
                               vmin=self.vmin[i].item(), vmax=self.vmax[i].item())
        plt.tight_layout()
        return fig, axs