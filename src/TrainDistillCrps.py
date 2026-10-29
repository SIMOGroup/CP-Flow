"""Phase 2 (variant): one-step distillation with an added data term (fair CRPS).

Run from the src/ folder:
    python TrainDistill2.py


COR
AUC
    
Same three teacher-matching terms as TrainDistill.py, plus a proper scoring
rule against the ERA5-Land residual so the student is no longer bounded by
the teacher and is directly rewarded for ensemble spread:

    L = L_distil + w_boundary * L_boundary + w_align * L_align + w_crps * L_crps

    L_crps : two-member fair CRPS of the one-step student samples at t_star,
             x^a = x0^a + (T-eps) v(x0^a, t_star),  x^b likewise with fresh noise,
             CRPS_fair = 0.5 (|x^a - r| + |x^b - r|) - 0.5 |x^a - x^b|
             computed in normalised residual space over land pixels.

Checkpoint selection, LR schedule and early stopping use the same CRPS on the
2024 validation year (EMA weights, fixed noise seed), not the teacher-matching
loss.

Outputs (model_final/):
    distill2_best_{tag}.pt     EMA weights with the best validation CRPS  <- use this
    distill2_{tag}.pt          EMA weights at the end of training
    distill2_last_{tag}.pt     online weights, last epoch
    distill2_ema_last_{tag}.pt EMA state, last epoch (for resuming)
"""

import copy
import os
from typing import Dict
import matplotlib.pyplot as plt
import torch
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from Dataset import UpscaleDatasetMeo
from ema import ExponentialMovingAverage
from Network import FMPrecond
from TrainDistill import DistillLoss, sample_model

# one_step_sampler returns x0 + (T - eps) * v; use the same map during training
ENDPOINT_SCALE = 1.0 - 1e-3
VARNAMES = ["t2m", "u10", "v10", "d2m", "tp"]

def fair_crps_2member(xa, xb, y):
    """Pixel-wise fair CRPS of a two-member ensemble (Ferro 2014). Can be < 0."""
    return 0.5 * ((xa - y).abs() + (xb - y).abs()) - 0.5 * (xa - xb).abs()

class DistillCRPSLoss(DistillLoss):
    """DistillLoss + fair-CRPS data term on one-step samples at t_star."""

    def __init__(self, teacher, sigma_p: float = 1.0,
                 w_distil: float = 1.0, w_boundary: float = 0.1,
                 w_align: float = 0.015, w_crps: float = 0.1,
                 t_star: float = 0.99):
        super().__init__(teacher, sigma_p=sigma_p, w_distil=w_distil,
                         w_boundary=w_boundary, w_align=w_align)
        self.w_crps = w_crps
        self.t_star = t_star

    def __call__(self, student, x1, condition_img=None,
                 class_labels=None, land_mask=None) -> Dict[str, torch.Tensor]:
        device = x1.device
        B      = x1.shape[0]

        x0     = self.sigma_p * torch.randn_like(x1)
        x0b    = self.sigma_p * torch.randn_like(x1)   # second member for the CRPS term
        t      = torch.rand(B, device=device) * (1.0 - 1e-3) + 1e-3
        s      = torch.clamp(t + 0.05, max=1.0)
        t_step = s - t
        t_min  = torch.full_like(t, 1e-3)
        t_star = torch.full_like(t, self.t_star)

        losses = {}

        # One 5B forward pass: (x0,t), (x0,s), (x0,t_min) for the distillation
        # terms and (x0,t*), (x0b,t*) for the two CRPS members.
        v_all = student(torch.cat([x0, x0, x0, x0, x0b]),
                        torch.cat([t, s, t_min, t_star, t_star]),
                        condition_img=condition_img.repeat(5, 1, 1, 1),
                        class_labels=class_labels.repeat(5, 1))
        v_pred_t, v_pred_s, v_pred_tmin, v_a, v_b = v_all.chunk(5, dim=0)

        # L_distil (identical to TrainDistill.py)
        xt          = x0 + t.view(-1, 1, 1, 1) * v_pred_t.detach()
        v_teacher_t = self._teacher_v(xt, t, s, t_step, condition_img, class_labels)
        delta_lambda = (t_step / s).view(-1, 1, 1, 1)
        target       = (v_pred_t + delta_lambda * (v_teacher_t - v_pred_t)).detach()
        losses["loss_distil"] = self._masked_mean((v_pred_s - target).pow(2), land_mask)

        # L_boundary
        with torch.no_grad():
            v_teach_tmin = self.teacher(x0, t_min, condition_img=condition_img,
                                        class_labels=class_labels)
        losses["loss_boundary"] = self._masked_mean(
            (v_pred_tmin - v_teach_tmin).pow(2), land_mask)

        # L_align
        err_a = (v_pred_t - v_teacher_t).pow(2)
        if land_mask is not None:
            mask = land_mask.to(err_a.device).unsqueeze(0).unsqueeze(0)
            n_land_ch = mask.sum() * err_a.shape[1]
            per = (err_a * mask).view(B, -1).sum(dim=1) / n_land_ch
        else:
            per = err_a.view(B, -1).mean(dim=1)
        losses["loss_align"] = ((1.0 - t) * per).mean()

        # L_crps: data term on the actual one-step samples used at inference
        xa = x0  + ENDPOINT_SCALE * v_a
        xb = x0b + ENDPOINT_SCALE * v_b
        losses["loss_crps"] = self._masked_mean(fair_crps_2member(xa, xb, x1), land_mask)

        losses["total"] = (
            self.w_distil     * losses["loss_distil"]
            + self.w_boundary * losses["loss_boundary"]
            + self.w_align    * losses["loss_align"]
            + self.w_crps     * losses["loss_crps"]
        )
        return losses

LOSS_KEYS = ("loss_distil", "loss_boundary", "loss_align", "loss_crps", "total")

def training_step(student, loss_fn, optimiser, data_loader, scaler, step,
                  accum=2, writer=None, device="cuda", pbar=None, ema=None,
                  log_every=50):
    student.train()
    # accumulate on the GPU; only sync (.item()) every log_every iterations
    agg = {k: torch.zeros((), device=device) for k in LOSS_KEYS}
    n = 0
    for i, batch in enumerate(data_loader):
        image_input  = batch["inputs"].to(device, non_blocking=True)
        image_output = batch["targets"].to(device, non_blocking=True)
        labels = torch.stack((batch["doy"].to(device),
                              batch["hour"].to(device)), dim=1)
        land_mask = batch["land_mask"][0]

        with torch.amp.autocast(device_type="cuda"):
            losses = loss_fn(student, image_output, condition_img=image_input,
                             class_labels=labels, land_mask=land_mask)

        scaler.scale(losses["total"]).backward()
        for k in LOSS_KEYS:
            agg[k] += losses[k].detach().float()
        n += 1

        if (i + 1) % accum == 0:
            scaler.step(optimiser)
            scaler.update()
            optimiser.zero_grad(set_to_none=True)
            if ema is not None:
                ema.update(student.parameters())

        if (i + 1) % log_every == 0:
            total_now = (agg["total"] / n).item()
            if writer is not None:
                writer.add_scalar("loss/train_total_running", total_now,
                                  step * len(data_loader) + i)
            if pbar is not None:
                pbar.set_postfix_str(s=f"Loss: {total_now:.4f}")
        if pbar is not None:
            pbar.update(1)

    return {k: (v / max(n, 1)).item() for k, v in agg.items()}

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

def main(w_crps=0.1, num_epochs=30):
    """w_crps: weight of the CRPS term; num_epochs: maximum epochs (early stopping may end sooner).
    See TrainDistill2_crps003.py / _crps03.py."""
    batch_size = 12          # 5B forward per step; lower to 8 if out of memory
    learning_rate = 1e-5
    accum = 2
    ema_decay = 0.999
    t_star = 0.99            # inference control time; the CRPS term trains this exact map
    sample_every = 5         # epochs between preview figures, 0 = off

    # Loss weights. w_crps is the main argument: pick the value with the best
    # *validation* CRPS (never the 2025 test year).
    w_distil   = 1.0
    w_boundary = 0.1
    w_align    = 0.015
    sigma_p    = 1.0
    run_tag = f"sp{sigma_p}_w{w_distil}_{w_boundary}_{w_align}_crps{w_crps}"
    results_dir = f"./results_distill2_crps{w_crps}"   # per-run, so sweeps don't overwrite
    runs_dir    = f"./runs_distill2_crps{w_crps}"
    print(f"Run tag: {run_tag}")

    teacher_ckpt = "./model_final/flowmatching.pt"
    # Student initialisation: the teacher (fresh distillation, comparable to
    # TrainDistill.py) or an existing student, e.g. "./model_final/distill.pt",
    # to fine-tune with the CRPS term in fewer epochs.
    init_ckpt = teacher_ckpt

    os.makedirs(results_dir, exist_ok=True)
    os.makedirs('./model_final', exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    # fixed 200x200 inputs: let cuDNN pick the fastest kernels; TF32 for fp32 matmuls
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    teacher = FMPrecond((200, 200), 12, 5, label_dim=2).to(device)
    teacher.load_state_dict(torch.load(teacher_ckpt, map_location=device, weights_only=True))

    student = FMPrecond((200, 200), 12, 5, label_dim=2).to(device)
    student.load_state_dict(torch.load(init_ckpt, map_location=device, weights_only=True))

    if torch.cuda.device_count() > 1:
        print(f"Using {torch.cuda.device_count()} GPUs")
        student = torch.nn.DataParallel(student)

    era5_dir   = "/mnt/data/minhnn3/full_data"
    target_dir = "/mnt/data/minhnn3/target"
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

    loss_fn = DistillCRPSLoss(
        teacher, sigma_p=sigma_p,
        w_distil=w_distil, w_boundary=w_boundary,
        w_align=w_align, w_crps=w_crps, t_star=t_star,
    )
    optimiser = torch.optim.AdamW(student.parameters(), lr=learning_rate, weight_decay=1e-2)
    scheduler = ReduceLROnPlateau(optimiser, mode='min', factor=0.5, patience=5, min_lr=1e-8)
    scaler = torch.cuda.amp.GradScaler()
    writer = SummaryWriter(runs_dir)
    ema = ExponentialMovingAverage(student.parameters(), decay=ema_decay)

    # Reference: validation CRPS of the initial student before any CRPS training
    ema.store(student.parameters()); ema.copy_to(student.parameters())
    init_crps, init_per = validation_crps(student, dataloader_val, sigma_p, t_star, device)
    ema.restore(student.parameters())
    print(f"Initial val CRPS (normalised): {init_crps:.4f} | " +
          " ".join(f"{v}={c:.4f}" for v, c in zip(VARNAMES, init_per)))

    train_losses, val_crps_hist = [], []
    early_stop_patience = 10
    min_delta = 1e-4
    best_val_crps = float('inf')
    patience_counter = 0

    disable_pbar = 'SLURM_JOB_ID' in os.environ
    pbar = tqdm(total=num_epochs * len(dataloader_train), desc="Training", unit="batch",
                disable=disable_pbar, dynamic_ncols=True, miniters=50, mininterval=0.5)

    for step in range(num_epochs):
        pbar.set_description(f"Epoch {step+1}/{num_epochs}")
        stats = training_step(student, loss_fn, optimiser, dataloader_train,
                              scaler, step, accum=accum, writer=writer,
                              device=device, pbar=pbar, ema=ema)
        train_losses.append(stats["total"])
        for k, v in stats.items():
            writer.add_scalar(f"epoch/{k}", v, step)

        # validate (and preview) with the EMA weights, which are what we export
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
            torch.save(_state(student), f"./model_final/distill2_best_{run_tag}.pt")
            improved = " *"
        else:
            patience_counter += 1
            improved = ""

        if sample_every and step % sample_every == 0:
            (fig, _), pred_err, _ = sample_model(student, dataloader_val, device,
                                                 t_realism=t_star)
            fig.savefig(f"{results_dir}/ep{step:04d}.png", dpi=150)
            plt.close(fig)
            writer.add_scalar("error/one_step_l1_ema", pred_err, step)

        ema.restore(student.parameters())
        scheduler.step(val_crps)

        print(f"Epoch {step+1}/{num_epochs} | Train: {stats['total']:.4f} "
              f"(distil {stats['loss_distil']:.4f}, crps {stats['loss_crps']:.4f}) | "
              f"Val CRPS: {val_crps:.4f}{improved} | " +
              " ".join(f"{v}={c:.4f}" for v, c in zip(VARNAMES, val_per)) +
              f" | LR: {optimiser.param_groups[0]['lr']:.2e}")

        torch.save(_state(student), f"./model_final/distill2_last_{run_tag}.pt")
        torch.save(ema.state_dict(), f"./model_final/distill2_ema_last_{run_tag}.pt")

        if patience_counter >= early_stop_patience:
            print(f"Early stopping triggered after {step+1} epochs.")
            break

    pbar.close()

    # Export final EMA student
    ema.store(student.parameters())
    ema.copy_to(student.parameters())
    ckpt_path = f"./model_final/distill2_{run_tag}.pt"
    torch.save(_state(student), ckpt_path)
    ema.restore(student.parameters())
    print(f"Final EMA student saved to {ckpt_path}")
    print(f"Best val CRPS {best_val_crps:.4f} (initial {init_crps:.4f}) → "
          f"./model_final/distill2_best_{run_tag}.pt")

    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label="Train total loss", linewidth=2)
    plt.plot(val_crps_hist, label="Val CRPS (EMA)", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Distill + CRPS Training Curves")
    plt.legend()
    plt.grid(True)
    plt.savefig(f"{results_dir}/loss_curve.png", dpi=150)
    plt.close()
    print(f"TensorBoard logs are in {runs_dir}")

if __name__ == "__main__":
    main()
