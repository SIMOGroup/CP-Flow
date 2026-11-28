"""One-step student distilled from the flow-matching teacher with the OFTSR losses.

    python src/TrainStudent.py    (--help for the settings)

Output: model_checkpoint/distill_new.pt and .json; logs in runs/distill/
"""

import argparse
import copy
import json
import os
from typing import Dict
from Dataset import UpscaleDatasetMeo
import matplotlib.pyplot as plt
import torch
import numpy as np
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from ema import ExponentialMovingAverage
from Network import FMPrecond
from paths import ERA5_DIR, TARGET_DIR, MODEL_DIR, RUNS_DIR, CHECKPOINTS

# one_step_sampler returns x0 + (T - eps) * v; use the same map for validation
ENDPOINT_SCALE = 1.0 - 1e-3
VARNAMES = ["t2m", "u10", "v10", "d2m", "tp"]

def fair_crps_2member(xa, xb, y):
    """Pixel-wise fair CRPS of a two-member ensemble (Ferro 2014). Can be < 0."""
    return 0.5 * ((xa - y).abs() + (xb - y).abs()) - 0.5 * (xa - xb).abs()

class DistillLoss:
    """OFTSR distillation loss: L_distil + 0.1 L_BC + 0.01 L_align, with the frozen
    teacher's velocity from one RK2 midpoint step. Settings as in the official OFTSR code:
    t ~ U[0.01, 0.99], s = min(t + 0.05, 0.99), (1-t)^2 alignment weight."""
    T_MIN  = 0.01
    T_MAX  = 0.99
    T_STEP = 0.05

    def _teacher_v(self, xt, t, s, t_step, cond, labels):
        """One RK2 midpoint step of the teacher ODE from t toward s.

        Evaluates the teacher twice (at t and at the midpoint t2 = 0.5*(t+s))
        and returns v2 - the midpoint velocity, which is a 2nd-order estimate
        of the true ODE velocity over [t, s].
        """
        with torch.no_grad():
            v_t = self.teacher(xt, t, condition_img=cond, class_labels=labels)
            x2  = xt + 0.5 * t_step.view(-1, 1, 1, 1) * v_t   # Euler half-step
            t2  = 0.5 * s + 0.5 * t                           # midpoint time
            v2  = self.teacher(x2, t2, condition_img=cond, class_labels=labels)
            return v2  # midpoint velocity used as the bootstrapped target

    def __init__(self, teacher, sigma_p: float = 1.0,
                 w_distil: float = 1.0, w_boundary: float = 0.1,
                 w_align: float = 0.01):
        self.teacher  = copy.deepcopy(teacher)
        self.teacher.eval()
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        self.sigma_p    = sigma_p
        self.w_distil   = w_distil
        self.w_boundary = w_boundary
        self.w_align    = w_align

    @staticmethod
    def _masked_mean(t, mask):
        if mask is None:
            return t.mean()
        m = mask.to(t.device).unsqueeze(0).unsqueeze(0).expand_as(t)
        return t[m].mean()

    def __call__(self, student, x1, condition_img=None,
                 class_labels=None, land_mask=None) -> Dict[str, torch.Tensor]:
        device = x1.device
        B      = x1.shape[0]

        x0     = self.sigma_p * torch.randn_like(x1)   # noise-augmented LR (residual space)
        t      = torch.rand(B, device=device) * (self.T_MAX - self.T_MIN) + self.T_MIN
        s      = torch.clamp(t + self.T_STEP, max=self.T_MAX)  # target time; dt=0.05 fixed step size
        t_step = s - t
        t_min  = torch.full_like(t, self.T_MIN)

        losses = {}

        # Student velocities at t, s and t_min, all evaluated at the same noise x0
        # (not at x_t) - this is what makes it a one-step sampler.
        # One forward pass on a 3B batch instead of three passes on B: same
        # result (GroupNorm is per-sample) but much better GPU utilisation.
        v_all = student(x0.repeat(3, 1, 1, 1), torch.cat([t, s, t_min]),
                        condition_img=condition_img.repeat(3, 1, 1, 1),
                        class_labels=class_labels.repeat(3, 1))
        v_pred_t, v_pred_s, v_pred_tmin = v_all.chunk(3, dim=0)
        # Approximate x_t from the student prediction
        xt          = x0 + t.view(-1, 1, 1, 1) * v_pred_t.detach()
        v_teacher_t = self._teacher_v(xt, t, s, t_step, condition_img, class_labels)

        # L_distil: bootstrapped ODE target - student at s must match the
        # linearly blended teacher correction (v_boot formula)
        delta_lambda = (t_step / s).view(-1, 1, 1, 1)
        target       = (v_pred_t + delta_lambda * (v_teacher_t - v_pred_t)).detach()
        losses["loss_distil"] = self._masked_mean((v_pred_s - target).pow(2), land_mask)

        # L_boundary: at t=t_min, student must agree with teacher exactly.
        with torch.no_grad():
            v_teach_tmin = self.teacher(x0, t_min, condition_img=condition_img,
                                        class_labels=class_labels)
        losses["loss_boundary"] = self._masked_mean(
            (v_pred_tmin - v_teach_tmin).pow(2), land_mask)

        # L_align: ||(1-t)(v_student - v_teacher)||^2, i.e. the gap between the
        # student and teacher endpoint estimates (OFTSR Eq. 10)
        err_a = (v_pred_t - v_teacher_t).pow(2)  # (B, C, H, W)
        if land_mask is not None:
            mask = land_mask.to(err_a.device).unsqueeze(0).unsqueeze(0)
            n_land_ch = mask.sum() * err_a.shape[1]
            per = (err_a * mask).view(B, -1).sum(dim=1) / n_land_ch
        else:
            per = err_a.view(B, -1).mean(dim=1)
        losses["loss_align"] = ((1.0 - t).pow(2) * per).mean()

        losses["total"] = (
            self.w_distil   * losses["loss_distil"]
            + self.w_boundary * losses["loss_boundary"]
            + self.w_align    * losses["loss_align"]
        )
        return losses

def training_step(student, distill_fn, optimiser, data_loader, scaler, step,
                  accum=8, writer=None, device="cuda", pbar=None, ema=None):
    student.train()
    agg = {"loss_distil": 0.0, "loss_boundary": 0.0,
           "loss_align": 0.0, "total": 0.0}
    n = 0

    step_total = 0.0
    for i, batch in enumerate(data_loader):
        image_input   = batch["inputs"].to(device)
        image_output = batch["targets"].to(device)
        day = batch["doy"].to(device)
        hour = batch["hour"].to(device)
        condition_params = torch.stack((day, hour), dim=1)

        land_mask = batch.get("land_mask", None)
        if land_mask is not None and land_mask.dim() > 2:
            land_mask = land_mask[0]

        with torch.amp.autocast(device_type="cuda"):
            losses = distill_fn(student, image_output,
                                condition_img=image_input,
                                class_labels=condition_params,
                                land_mask=land_mask)
            loss   = losses["total"]

        scaler.scale(loss).backward()
        step_total += loss.item()
        for k in agg:
            agg[k] += losses[k].item()
        n += 1

        if (i + 1) % accum == 0:
            scaler.step(optimiser)
            scaler.update()
            optimiser.zero_grad(set_to_none=True)

            if ema is not None:
                ema.update(student.parameters())

            if writer is not None:
                writer.add_scalar("loss/distill_total", step_total / accum,
                                    step * len(data_loader) + i)
            step_total = 0.0

        if pbar is not None:
            pbar.update(1)
            pbar.set_postfix_str(s=f"Loss: {loss.item():.4f}")

    return {k: v / max(n, 1) for k, v in agg.items()}

@torch.no_grad()
def validation_crps(student, data_loader, sigma_p, t_star, device="cuda", seed=0):
    """Land-masked two-member fair CRPS of one-step samples (normalised residuals).

    Uses a fixed noise seed so values are comparable across epochs.
    Returns (channel-mean CRPS, per-channel CRPS list).
    """
    student.eval()
    acc = torch.zeros(len(VARNAMES), device=device, dtype=torch.float64)
    cnt = torch.zeros((), device=device, dtype=torch.float64)
    rng_devices = [torch.cuda.current_device()] if device == "cuda" else []
    with torch.random.fork_rng(devices=rng_devices):
        torch.manual_seed(seed)
        for batch in data_loader:
            cond   = batch["inputs"].to(device, non_blocking=True)
            y      = batch["targets"].to(device, non_blocking=True)
            labels = torch.stack((batch["doy"].to(device),
                                  batch["hour"].to(device)), dim=1)
            land   = batch["land_mask"][0].to(device)
            B      = y.shape[0]

            x0 = sigma_p * torch.randn((2 * B,) + tuple(y.shape[1:]), device=device)
            t  = torch.full((2 * B,), t_star, device=device)
            with torch.amp.autocast(device_type="cuda"):
                v = student(x0, t, condition_img=cond.repeat(2, 1, 1, 1),
                            class_labels=labels.repeat(2, 1))
            xa, xb = (x0 + ENDPOINT_SCALE * v).float().chunk(2, dim=0)
            crps = fair_crps_2member(xa, xb, y)                 # (B, 5, H, W)
            acc += crps[:, :, land].sum(dim=(0, 2)).double()
            cnt += B * land.sum()
    per_ch = (acc / cnt).cpu().tolist()
    return sum(per_ch) / len(per_ch), per_ch

def _state(model):
    return (model.module.state_dict() if isinstance(model, torch.nn.DataParallel)
            else model.state_dict())

def student_args(description, out_default):
    """Settings shared by the two student scripts, defaults as in the paper."""
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--epochs", type=int, default=20, help="maximum epochs")
    p.add_argument("--patience", type=int, default=3,
                   help="early stopping on the validation CRPS of the EMA weights")
    p.add_argument("--batch_size", type=int, default=8, help="per step, before accumulation")
    p.add_argument("--accum", type=int, default=2, help="gradient accumulation steps")
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--out", default=out_default, help="checkpoint name in MODEL_DIR")
    return p

def save_record(args, **results):
    """Settings and results of the run, next to the checkpoint."""
    path = os.path.splitext(os.path.join(MODEL_DIR, args.out))[0] + ".json"
    with open(path, "w") as f:
        json.dump({**vars(args), **results}, f, indent=2)
    print(f"Settings and results saved to {path}")

def main(args):
    """Student without the CRPS term, selected by the validation CRPS of the EMA weights."""
    num_epochs = args.epochs
    early_stop_patience = args.patience
    batch_size = args.batch_size
    learning_rate = args.lr
    accum = args.accum
    ema_decay = 0.999
    t_star = 0.99            # inference control time, used for the validation CRPS

    # loss weights of OFTSR, fixed (saved in the settings record)
    w_distil   = 1.0
    w_boundary = 0.1
    w_align    = 0.01
    sigma_p    = 1.0

    teacher_ckpt = os.path.join(MODEL_DIR, CHECKPOINTS["fm"])
    run_dir   = os.path.join(RUNS_DIR, "distill")
    ckpt_path = os.path.join(MODEL_DIR, args.out)
    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    # fixed 200x200 inputs: let cuDNN pick the fastest kernels; TF32 for fp32 matmuls
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    teacher = FMPrecond((200, 200), 12, 5, label_dim=2).to(device)
    teacher.load_state_dict(torch.load(teacher_ckpt, map_location=device, weights_only=True))

    # student is initialised from the teacher weights
    student = FMPrecond((200, 200), 12, 5, label_dim=2).to(device)
    student.load_state_dict(torch.load(teacher_ckpt, map_location=device, weights_only=True))

    if torch.cuda.device_count() > 1:
        print(f"Using {torch.cuda.device_count()} GPUs")
        student = torch.nn.DataParallel(student)

    era5_dir, target_dir = ERA5_DIR, TARGET_DIR
    dataset_train = UpscaleDatasetMeo(era5_dir, target_dir, year_start=2016, year_end=2024,
                                      constant_variables=["lsm", "z"])
    dataset_val = UpscaleDatasetMeo(era5_dir, target_dir, year_start=2024, year_end=2025,
                                    constant_variables=["lsm", "z"])

    dataloader_train = torch.utils.data.DataLoader(
        dataset_train, batch_size=batch_size, shuffle=True, num_workers=4,
        pin_memory=True, drop_last=True, persistent_workers=True)
    dataloader_val = torch.utils.data.DataLoader(
        dataset_val, batch_size=batch_size, shuffle=False, num_workers=4,
        pin_memory=True, persistent_workers=True)

    distill_fn = DistillLoss(
        teacher, sigma_p=sigma_p,
        w_distil=w_distil, w_boundary=w_boundary,
        w_align=w_align,
    )
    optimiser  = torch.optim.AdamW(student.parameters(), lr=learning_rate, weight_decay=1e-2)
    scheduler  = ReduceLROnPlateau(optimiser, mode='min', factor=0.5, patience=5, min_lr=1e-8)
    scaler = torch.cuda.amp.GradScaler()
    writer = SummaryWriter(os.path.join(run_dir, "tensorboard"))
    ema = ExponentialMovingAverage(student.parameters(), decay=ema_decay)

    # Reference: validation CRPS of the initial student (the teacher weights)
    init_crps, init_per = validation_crps(student, dataloader_val, sigma_p, t_star, device)
    print(f"Initial val CRPS (normalised): {init_crps:.4f} | " +
          " ".join(f"{v}={c:.4f}" for v, c in zip(VARNAMES, init_per)))

    train_losses, val_crps_hist = [], []
    min_delta = 1e-4
    best_val_crps = float('inf')
    patience_counter = 0

    disable_pbar = 'SLURM_JOB_ID' in os.environ
    total_batches = num_epochs * len(dataloader_train)
    pbar = tqdm(total=total_batches, desc="Training", unit="batch",
                disable=disable_pbar, dynamic_ncols=True,
                miniters=50, mininterval=0.5)

    for step in range(num_epochs):
        stats = training_step(student, distill_fn, optimiser, dataloader_train,
                              scaler, step, accum=accum, writer=writer,
                              device=device, pbar=pbar, ema=ema)

        train_losses.append(stats["total"])
        for k, v in stats.items():
            writer.add_scalar(f"epoch/{k}", v, step)

        # validate with the EMA weights, which are what we export
        ema.store(student.parameters())
        ema.copy_to(student.parameters())

        val_crps, val_per = validation_crps(student, dataloader_val, sigma_p, t_star, device)
        val_crps_hist.append(val_crps)
        writer.add_scalar("val/crps_mean", val_crps, step)
        for v, c in zip(VARNAMES, val_per):
            writer.add_scalar(f"val/crps_{v}", c, step)

        if val_crps < best_val_crps - min_delta:
            best_val_crps = val_crps
            patience_counter = 0
            torch.save(_state(student), ckpt_path)
            improved = " *"
        else:
            patience_counter += 1
            improved = ""

        ema.restore(student.parameters())
        scheduler.step(val_crps)

        print(f"Epoch {step+1}/{num_epochs} | Train: {stats['total']:.4f} "
              f"(distil {stats['loss_distil']:.4f}) | "
              f"Val CRPS: {val_crps:.4f}{improved} | " +
              " ".join(f"{v}={c:.4f}" for v, c in zip(VARNAMES, val_per)) +
              f" | LR: {optimiser.param_groups[0]['lr']:.2e}")

        # last-online + last-ema snapshots
        torch.save(_state(student), os.path.join(run_dir, "last.pt"))
        torch.save(ema.state_dict(), os.path.join(run_dir, "ema_last.pt"))

        if patience_counter >= early_stop_patience:
            print(f"Early stopping triggered after {step+1} epochs.")
            break

    pbar.close()

    # final EMA weights, kept with the logs
    ema.store(student.parameters())
    ema.copy_to(student.parameters())
    torch.save(_state(student), os.path.join(run_dir, "ema_final.pt"))
    ema.restore(student.parameters())
    print(f"Best val CRPS {best_val_crps:.4f} (initial {init_crps:.4f}) -> {ckpt_path}")
    save_record(args, best_val_crps=best_val_crps, initial_val_crps=init_crps,
                epochs_run=len(val_crps_hist), best_epoch=int(np.argmin(val_crps_hist)) + 1,
                w_distil=w_distil, w_boundary=w_boundary, w_align=w_align, sigma_p=sigma_p,
                t_star=t_star, ema_decay=ema_decay)

    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label="Train total loss", linewidth=2)
    plt.plot(val_crps_hist, label="Val CRPS (EMA)", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Distill Training Curves")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(run_dir, "loss_curve.png"), dpi=150)
    plt.close()
    print(f"Loss curve and TensorBoard logs are in {run_dir}")

if __name__ == "__main__":
    main(student_args("Student without the CRPS term", CHECKPOINTS["lambda0"]).parse_args())