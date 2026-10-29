"""Phase 2: distill the flow-matching teacher into a one-step student.

Run from the src/ folder:
    python TrainDistill.py

Three-term distillation loss (v_boot):
    L_distil   : ODE-consistency between student v(x0,t) and v(x0,s)
    L_boundary : align student and teacher at t=t_min
    L_align    : soft alignment of student v(x0,t) with teacher v(xt,t)
"""

import copy
import os
from typing import Dict
from Dataset import UpscaleDatasetMeo
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from ema import ExponentialMovingAverage
from Network import FMPrecond

from sampling import one_step_sampler

class DistillLoss:
    """Three-term v_boot distillation loss (consistency distillation for flow matching).

    The goal is to train a one-step student that mimics the multi-step teacher ODE.
    The teacher is frozen and evaluated with RK2 to provide a high-quality velocity
    target that the student is pushed to reproduce in a single forward pass.

    Three loss terms:
      L_distil   (weight 1.0) : ODE consistency - student v at s must match the
                                 teacher's bootstrapped velocity target derived from t→s.
      L_boundary (weight 0.1) : anchor at t_min - prevents the student from drifting
                                 at the boundary where one-step inference starts.
      L_align    (weight 0.015): soft velocity regularisation - weighted by (1-t)
                                 so early times (more noise) get stronger supervision.
    """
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
                 w_align: float = 0.015):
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
        t      = torch.rand(B, device=device) * (1.0 - 1e-3) + 1e-3
        s      = torch.clamp(t + 0.05, max=1.0)  # target time; dt=0.05 fixed step size
        t_step = s - t
        t_min  = torch.full_like(t, 1e-3)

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

        # L_align: pixel-wise velocity alignment weighted by (1-t)
        err_a = (v_pred_t - v_teacher_t).pow(2)  # (B, C, H, W)
        if land_mask is not None:
            mask = land_mask.to(err_a.device).unsqueeze(0).unsqueeze(0)
            n_land_ch = mask.sum() * err_a.shape[1]
            per = (err_a * mask).view(B, -1).sum(dim=1) / n_land_ch
        else:
            per = err_a.view(B, -1).mean(dim=1)
        losses["loss_align"] = ((1.0 - t) * per).mean()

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
def validation_step(student, distill_fn, data_loader, device="cuda"):
    student.eval()
    epoch_losses = []
    for batch in data_loader:
        image_input  = batch["inputs"].to(device)
        image_output = batch["targets"].to(device)
        labels = torch.stack((batch["doy"].to(device),
                              batch["hour"].to(device)), dim=1)
        land_mask = batch.get("land_mask", None)
        if land_mask is not None and land_mask.dim() > 2:
            land_mask = land_mask[0]

        with torch.amp.autocast(device_type="cuda"):
            losses = distill_fn(student, image_output,
                                condition_img=image_input,
                                class_labels=labels,
                                land_mask=land_mask)
        epoch_losses.append(losses["total"].item())
    return sum(epoch_losses) / len(epoch_losses)

@torch.no_grad()
def sample_model(student, dataloader, device="cuda", t_realism: float = 0.99):
    """One-step sample from the distilled student.

    t_realism controls the fidelity-realism trade-off:
        ~1.0  →  high realism
        ~0.0  →  high fidelity
    """
    student.eval()
    batch  = next(iter(dataloader))
    images_input   = batch["inputs"].to(device)
    coarse, fine = batch["coarse"], batch["fine"]
    condition_params = torch.stack((
        batch["doy"].to(device),
        batch["hour"].to(device)), dim=1)

    x0 = torch.randn((images_input.shape[0], 5,
                      images_input.shape[2], images_input.shape[3]), device=device)

    pred_resid, nfe = one_step_sampler(
        student, x0,
        condition_img=images_input,
        class_labels=condition_params,
        t_realism=t_realism,
    )

    predicted = dataloader.dataset.residual_to_fine_image(
        pred_resid.detach().cpu().float(), coarse)
    
    fig, ax = dataloader.dataset.plot_batch(coarse, fine, predicted)

    plt.subplots_adjust(wspace=0, hspace=0)
    pred_err = torch.mean(torch.abs(fine - predicted)).item()
    return (fig, ax), pred_err, nfe

def main():
    batch_size = 12
    learning_rate = 1e-5
    num_epochs = 30
    accum = 2
    ema_decay = 0.999
    t_realism = 0.99

    # Loss weights - encoded into checkpoint filenames for traceability
    w_distil   = 1.0
    w_boundary = 0.1
    w_align    = 0.015
    sigma_p    = 1.0
    run_tag = f"sp{sigma_p}_w{w_distil}_{w_boundary}_{w_align}"

    teacher_ckpt = "./model_final/flowmatching.pt"

    os.makedirs('./results_distill', exist_ok=True)
    os.makedirs('./model_final', exist_ok=True)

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

    distill_fn = DistillLoss(
        teacher, sigma_p=sigma_p,
        w_distil=w_distil, w_boundary=w_boundary,
        w_align=w_align,
    )
    optimiser  = torch.optim.AdamW(student.parameters(), lr=learning_rate, weight_decay=1e-2)
    scheduler  = ReduceLROnPlateau(optimiser, mode='min', factor=0.5, patience=5, min_lr=1e-8)
    scaler = torch.cuda.amp.GradScaler()
    writer = SummaryWriter("./runs_distill")
    ema = ExponentialMovingAverage(student.parameters(), decay=ema_decay)

    train_losses = []
    val_losses = []
    early_stop_patience = 10
    min_delta = 1e-4
    best_val_loss = float('inf')
    patience_counter = 0
    best_val_model_state = None

    disable_pbar = 'SLURM_JOB_ID' in os.environ
    total_batches = num_epochs * len(dataloader_train)
    pbar = tqdm(total=total_batches, desc="Training", unit="batch",
                disable=disable_pbar, dynamic_ncols=True,
                miniters=50, mininterval=0.5)

    best_err = float("inf")
    for step in range(num_epochs):
        stats = training_step(student, distill_fn, optimiser, dataloader_train,
                              scaler, step, accum=accum, writer=writer,
                              device=device, pbar=pbar, ema=ema)

        train_losses.append(stats["total"])
        for k, v in stats.items():
            writer.add_scalar(f"epoch/{k}", v, step)

        val_loss = validation_step(student, distill_fn, dataloader_val, device)
        val_losses.append(val_loss)
        scheduler.step(val_loss)
        writer.add_scalar("loss/val", val_loss, step)

        print(f"Epoch {step+1}/{num_epochs} | Train Loss: {stats['total']:.4f} | "
              f"Val Loss: {val_loss:.4f} | LR: {optimiser.param_groups[0]['lr']:.2e}")

        if val_loss < best_val_loss - min_delta:
            best_val_loss = val_loss
            patience_counter = 0
            best_val_model_state = copy.deepcopy(
                student.module.state_dict() if isinstance(student, torch.nn.DataParallel)
                else student.state_dict())
            torch.save(best_val_model_state, f"./model_final/distill_best_{run_tag}.pt")
        else:
            patience_counter += 1
            if patience_counter >= early_stop_patience:
                print(f"Early stopping triggered after {step+1} epochs.")
                break

        if True:  # check every epoch since distillation converges in ~10 epochs
            ema.store(student.parameters())
            ema.copy_to(student.parameters())
            (fig, _), pred_err, nfe = sample_model(student, dataloader_val, device,
                                                    t_realism=t_realism)
            fig.savefig(f"./results_distill/ep{step:04d}.png", dpi=300)
            plt.close(fig)
            writer.add_scalar("error/one_step_l1_ema", pred_err, step)
            writer.add_scalar("sample/nfe", nfe, step)

            if pred_err < best_err:
                best_err  = pred_err
                best_model_state = (student.module.state_dict()
                             if isinstance(student, torch.nn.DataParallel)
                             else student.state_dict())
                torch.save(best_model_state, f"./model_final/distill_ema_best_{run_tag}.pt")
            ema.restore(student.parameters())

        # last-online + last-ema snapshots
        last_model_state = (student.module.state_dict()
                     if isinstance(student, torch.nn.DataParallel)
                     else student.state_dict())
        torch.save(last_model_state, f"./model_final/distill_last_{run_tag}.pt")
        torch.save(ema.state_dict(), f"./model_final/distill_ema_last_{run_tag}.pt")

    pbar.close()

    # Export best EMA student for inference
    os.makedirs('./model_checkpoint', exist_ok=True)
    ema.store(student.parameters())
    ema.copy_to(student.parameters())
    final_student_state = (student.module.state_dict()
                           if isinstance(student, torch.nn.DataParallel)
                           else student.state_dict())
    ckpt_path = f"./model_final/distill_{run_tag}.pt"
    torch.save(final_student_state, ckpt_path)
    ema.restore(student.parameters())
    print(f"Student checkpoint saved to {ckpt_path}")

    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label="Train Loss", linewidth=2)
    plt.plot(val_losses, label="Val Loss", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Distill Training and Validation Loss Curves")
    plt.legend()
    plt.grid(True)
    plt.savefig("./results_distill/loss_curve_phys.png", dpi=300)
    plt.close()

    print("Training completed successfully, Sir.")
    print("Loss curve saved to ./results_distill/loss_curve_phys.png")
    print("TensorBoard logs are in ./runs_distill")

if __name__ == "__main__":
    main()