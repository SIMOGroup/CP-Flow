"""Phase 1: train the rectified flow-matching teacher.

Linear interpolation between noise (x0) and clean residual (x1):
    x_t = t * x1 + (1 - t) * x0        for t in [eps, T]
    target velocity:  v* = x1 - x0
    loss:             L = w(t) * || v_theta(x_t, t, cond) - v* ||
"""

import os
import copy
import matplotlib.pyplot as plt
import torch
from torch.utils.tensorboard import SummaryWriter
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm
from Dataset import UpscaleDatasetMeo
from Network import FMPrecond
from sampling import rk2_sampler, euler_sampler

class FMLoss:
    """Rectified flow-matching loss in residual space with ℓ1 objective.

    The model predicts the residual r = y_fine - y_coarse rather than the full
    fine field.  The LR context is provided entirely via conditional_img (the
    normalised coarse field), so x0 carries no LR information — it is pure
    scaled Gaussian noise:

        x0 = sigma_p * epsilon,   epsilon ~ N(0, I)

    In the full-image OFTSR formulation (Eq. 4) x0 = sqrt(1-σp²)·x_LR + σp·ε,
    but in residual space the LR component of the residual is approximately
    zero, so the formula reduces to σp·ε.  The sigma_p parameter therefore
    controls only ensemble diversity at inference: larger sigma_p → more
    diverse x0 draws → wider ensemble spread → better CRPS calibration.
    At sigma_p=1 (vanilla flow matching) diversity is maximised and
    individual sample quality is maintained through the conditioning signal.
    """
    def __init__(self, sigma_p: float = 1.0):
        self.sigma_p = sigma_p

    def __call__(self, net, images, conditional_img=None, labels=None,
                 land_mask=None):
        x1 = images                                          # clean residual
        x0 = self.sigma_p * torch.randn_like(x1)
        t  = torch.rand(x1.shape[0], device=x1.device) * (1.0 - 1e-3) + 1e-3
        x_t      = t.view(-1, 1, 1, 1) * x1 + (1 - t.view(-1, 1, 1, 1)) * x0
        target_v = x1 - x0
        pred_v   = net(x_t, t, condition_img=conditional_img, class_labels=labels)
        err = (pred_v - target_v).abs()
        if land_mask is not None:
            mask = land_mask.to(err.device).unsqueeze(0).unsqueeze(0)
            return err[mask.expand_as(err)].mean()
        return err.mean()

def training_step(model, loss_fn, optim, data_loader, scaler, step, 
                  accum=8, writer=None, device="cuda", pbar=None):
    model.train()
    epoch_losses = []
    step_loss = 0.0
    for i, batch in enumerate(data_loader):
        image_input = batch["inputs"].to(device)
        image_output = batch["targets"].to(device)
        labels = torch.stack((batch["doy"].to(device),
                              batch["hour"].to(device)), dim=1)
        
        land_mask = batch.get("land_mask", None)
        if land_mask is not None and land_mask.dim() > 2:
            land_mask = land_mask[0]

        with torch.amp.autocast(device_type="cuda"):
            loss = loss_fn(model, images=image_output,
                           conditional_img=image_input,
                           labels=labels,
                           land_mask=land_mask)

        scaler.scale(loss).backward()
        step_loss += loss.item()

        if (i + 1) % accum == 0:
            scaler.step(optim)
            scaler.update()
            optim.zero_grad(set_to_none=True)

            if writer is not None:
                writer.add_scalar("loss/train", step_loss / accum,
                                  step * len(data_loader) + i)
            step_loss = 0.0

        epoch_losses.append(loss.item())
                
        if pbar is not None:
            pbar.update(1)
            pbar.set_postfix_str(s=f"Loss: {loss.item():.4f}")

    return sum(epoch_losses) / len(epoch_losses)

@torch.no_grad()
def validation_step(model, loss_fn, data_loader, device="cuda"):
    model.eval()
    epoch_losses = []
    for batch in data_loader:
        image_input = batch["inputs"].to(device)
        image_output = batch["targets"].to(device)
        day = batch["doy"].to(device)
        hour = batch["hour"].to(device)
        condition_params = torch.stack((day, hour), dim=1)

        land_mask = batch.get("land_mask", None)
        if land_mask is not None and land_mask.dim() > 2:
            land_mask = land_mask[0]

        with torch.amp.autocast(device_type='cuda'):
            loss = loss_fn(net=model, images=image_output,
                           conditional_img=image_input,
                           labels=condition_params,
                           land_mask=land_mask)
        epoch_losses.append(loss.item())
    return sum(epoch_losses) / len(epoch_losses)

@torch.no_grad()
def sample_model(model, dataloader, device="cuda", sampler: str = "rk2", sample_N: int = 25):
    """Validate the teacher with a multi-step sampler.

    sampler   : 'rk2' or 'euler'
    sample_N  : number of ODE steps
    """
    model.eval()
    batch = next(iter(dataloader))
    images_input = batch["inputs"].to(device)
    coarse, fine = batch["coarse"], batch["fine"]

    condition_params = torch.stack((batch["doy"].to(device),
                                    batch["hour"].to(device)), dim=1)

    x0 = torch.randn((images_input.shape[0], 5,
                      images_input.shape[2], images_input.shape[3]), device=device)

    if sampler == "euler":
        pred_resid, nfe = euler_sampler(
            model, x0,
            condition_img=images_input,
            class_labels=condition_params,
            sample_N=sample_N,
        )
    else:
        pred_resid, nfe = rk2_sampler(
            model, x0,
            condition_img=images_input,
            class_labels=condition_params,
            sample_N=sample_N, rk2_r=0.5,
        )

    predicted = dataloader.dataset.residual_to_fine_image(
        pred_resid.detach().cpu().float(), coarse)
    
    fig, ax = dataloader.dataset.plot_batch(coarse, fine, predicted)
    plt.subplots_adjust(wspace=0, hspace=0)
    base_err = torch.mean(torch.abs(fine - coarse)).item()
    pred_err = torch.mean(torch.abs(fine - predicted)).item()

    return (fig, ax), (base_err, pred_err), nfe

def main():
    batch_size = 32
    learning_rate = 1e-4
    num_epochs = 150
    accum = 2

    os.makedirs('./result_fm', exist_ok=True)
    os.makedirs('./model_final', exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    # fixed 200x200 inputs: let cuDNN pick the fastest kernels; TF32 for fp32 matmuls
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    network = FMPrecond((200, 200), 12, 5, label_dim=2).to(device)

    if torch.cuda.device_count() > 1:
        print(f"Using {torch.cuda.device_count()} GPUs")
        network = torch.nn.DataParallel(network)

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

    scaler = torch.cuda.amp.GradScaler()
    optimiser = torch.optim.AdamW(network.parameters(), lr=learning_rate, weight_decay=1e-2)
    scheduler = ReduceLROnPlateau(optimiser, mode='min', factor=0.5, patience=10, min_lr=1e-7)

    writer = SummaryWriter("./runs_fm")
    loss_fn = FMLoss()

    # Early stopping
    early_stop_patience = 15
    min_delta = 1e-4
    best_val_loss = float('inf')
    patience_counter = 0
    best_model_state = None

    disable_pbar = 'SLURM_JOB_ID' in os.environ
    total_batches = num_epochs * len(dataloader_train)
    pbar = tqdm(total=total_batches, desc="Training", unit="batch",
                disable=disable_pbar, dynamic_ncols=True,
                miniters=50, mininterval=0.5)

    train_losses = []
    val_losses = []

    for step in range(num_epochs):
        pbar.set_description(f"Epoch {step+1}/{num_epochs}")

        epoch_loss = training_step(network, loss_fn, optimiser,
                                   dataloader_train, scaler, step,
                                   accum, writer, device, pbar=pbar)

        val_loss = validation_step(network, loss_fn, dataloader_val, device)

        scheduler.step(val_loss)

        writer.add_scalar("loss/train", epoch_loss, step)
        writer.add_scalar("loss/val", val_loss, step)

        train_losses.append(epoch_loss)
        val_losses.append(val_loss)

        print(f"Epoch {step+1}/{num_epochs} | Train Loss: {epoch_loss:.4f} | "
              f"Val Loss: {val_loss:.4f} | LR: {optimiser.param_groups[0]['lr']:.2e}")

        # Save best model
        if val_loss < best_val_loss - min_delta:
            best_val_loss = val_loss
            patience_counter = 0
            best_model_state = copy.deepcopy(
                network.module.state_dict() if isinstance(network, torch.nn.DataParallel)
                else network.state_dict())
            torch.save(best_model_state, "./model_final/flowmatching_best.pt")
        else:
            patience_counter += 1
            if patience_counter >= early_stop_patience:
                print(f"Early stopping triggered after {step+1} epochs.")
                break

        # Periodic sampling
        if step % 5 == 0:
            (fig, _), (base_err, pred_err), nfe = sample_model(network, dataloader_val, device, sampler="rk2", sample_N=25)
            fig.savefig(f"./result_fm/ep{step:04d}.png", dpi=300)
            plt.close(fig)

            writer.add_scalar("error/baseline_l1", base_err, step)
            writer.add_scalar("error/fm_l1", pred_err, step)
            writer.add_scalar("sample/nfe", nfe, step)

        if best_model_state is not None:
            torch.save(best_model_state, "./model_final/flowmatching_best.pt")

    pbar.close()

    # Export best model for inference
    os.makedirs('./model_checkpoint', exist_ok=True)
    if best_model_state is not None:
        torch.save(best_model_state, "./model_final/flowmatching.pt")
        print("Flow matching checkpoint saved to ./model_final/flowmatching.pt")

    # Final loss curve
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label="Train Loss", linewidth=2)
    plt.plot(val_losses, label="Val Loss", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Flow Matching Training and Validation Loss Curves")
    plt.legend()
    plt.grid(True)
    plt.savefig("./result_fm/loss_curve_phys.png", dpi=300)
    plt.close()

    print("Training completed successfully, Sir.")
    print("Loss curve saved to ./result_fm/loss_curve_phys.png")
    print("TensorBoard logs are in ./runs_fm")

if __name__ == "__main__":
    main()