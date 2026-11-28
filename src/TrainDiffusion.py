from Dataset import UpscaleDatasetMeo
import copy
import torch
import Network
from tqdm import tqdm
import matplotlib.pyplot as plt
from torch.utils.tensorboard import SummaryWriter
from torch.optim.lr_scheduler import ReduceLROnPlateau
import argparse
import json
import os
from paths import ERA5_DIR, TARGET_DIR, MODEL_DIR, RUNS_DIR, CHECKPOINTS

class EDMLoss:
    """EDM training loss (Karras et al. 2022).

    Samples noise level sigma from a log-normal distribution, adds noise to
    the clean target, and supervises the denoiser to recover the clean image.
    The loss is weighted by 1/sigma^2 (roughly) so all noise levels contribute
    equally in log-space rather than high-noise dominating.

    P_mean, P_std : parameters of the log-normal sigma distribution
    sigma_data    : expected std of the training data (used in preconditioning)
    """
    def __init__(self, P_mean=-1.2, P_std=1.2, sigma_data=1.0):
        self.P_mean = P_mean
        self.P_std = P_std
        self.sigma_data = sigma_data

    def __call__(self, net, images, conditional_img=None, labels=None,
                 augment_pipe=None, land_mask=None):
        rnd_normal = torch.randn([images.shape[0], 1, 1, 1], device=images.device)
        sigma = (rnd_normal * self.P_std + self.P_mean).exp()
        weight = (sigma ** 2 + self.sigma_data ** 2) / (sigma * self.sigma_data)**2
        y, augment_labels = augment_pipe(images) if augment_pipe is not None else (images, None)
        n = torch.randn_like(y) * sigma
        D_yn = net(y + n, sigma, conditional_img, labels,
                   augment_labels=augment_labels)
        loss = weight * ((D_yn - y) ** 2)   # (B, C, H, W)
        if land_mask is not None:
            mask = land_mask.to(loss.device).unsqueeze(0).unsqueeze(0)
            return loss[mask.expand_as(loss)].mean()
        return loss.mean()

def training_step(model, loss_fn, optimiser, data_loader, scaler, step,
                  accum=4, writer=None, device="cuda", pbar=None):
    """
    Function for a single training step.
    :param model: Instance of the Unet class
    :param loss_fn: Loss function
    :param optimiser: Optimiser to use
    :param data_loader: Data loader
    :param scaler: Scaler for mixed precision training
    :param step: Current step
    :param accum: Number of steps to accumulate gradients over
    :param writer: Tensorboard writer
    :param device: Device to use
    :param pbar: Shared tqdm progress bar (optional)
    :return: Loss value
    """
    model.train()
    epoch_losses = []
    step_loss = 0
    for i, batch in enumerate(data_loader):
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

        scaler.scale(loss).backward()
        step_loss += loss.item()

        if (i + 1) % accum == 0:
            scaler.step(optimiser)
            scaler.update()
            optimiser.zero_grad(set_to_none=True)

            if writer is not None:
                writer.add_scalar("Loss/train", step_loss / accum,
                                  step * len(data_loader) + i)
            step_loss = 0.0

        epoch_losses.append(loss.item())

        # Update the single shared progress bar
        if pbar is not None:
            pbar.update(1)
            pbar.set_postfix_str(s=f"Loss: {loss.item():.4f}")

    mean_loss = sum(epoch_losses) / len(epoch_losses)
    return mean_loss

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

def parse_args():
    p = argparse.ArgumentParser(description="Train the EDM diffusion baseline")
    p.add_argument("--epochs", type=int, default=150, help="maximum epochs")
    p.add_argument("--patience", type=int, default=15, help="early stopping on the validation loss")
    p.add_argument("--batch_size", type=int, default=32, help="per step, before accumulation")
    p.add_argument("--accum", type=int, default=2, help="gradient accumulation steps")
    p.add_argument("--lr", type=float, default=0.0001)
    p.add_argument("--out", default=CHECKPOINTS["edm"], help="checkpoint name in MODEL_DIR")
    return p.parse_args()

def save_record(args, **results):
    """Settings and results of the run, next to the checkpoint."""
    path = os.path.splitext(os.path.join(MODEL_DIR, args.out))[0] + ".json"
    with open(path, "w") as f:
        json.dump({**vars(args), **results}, f, indent=2)
    print(f"Settings and results saved to {path}")

def main(args):
    batch_size = args.batch_size
    learning_rate = args.lr
    num_epochs = args.epochs
    accum = args.accum
    run_dir   = os.path.join(RUNS_DIR, "edm")
    ckpt_path = os.path.join(MODEL_DIR, args.out)

    # Create output directories
    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)

    # Define device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    # fixed 200x200 inputs: let cuDNN pick the fastest kernels; TF32 for fp32 matmuls
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    network = Network.EDMPrecond((200, 200), 12, 5, label_dim=2)
    network.to(device)

    if torch.cuda.device_count() > 1:
        print(f"Using {torch.cuda.device_count()} GPUs")
        network = torch.nn.DataParallel(network)

    # define the datasets
    era5_dir, target_dir = ERA5_DIR, TARGET_DIR
    dataset_train = UpscaleDatasetMeo(era5_dir, target_dir, year_start=2016, year_end=2024,
                                      constant_variables=["lsm", "z"])

    dataset_val = UpscaleDatasetMeo(era5_dir, target_dir, year_start=2024, year_end=2025,
                                    constant_variables=["lsm", "z"])

    dataloader_train = torch.utils.data.DataLoader(
        dataset_train, batch_size=batch_size, shuffle=True, num_workers=4, 
        pin_memory=True, drop_last=True, persistent_workers=True,)
    dataloader_val   = torch.utils.data.DataLoader(
        dataset_val, batch_size=batch_size, shuffle=False, num_workers=4, 
        pin_memory=True, persistent_workers=True)

    scaler = torch.cuda.amp.GradScaler()

    # define the optimiser
    optimiser = torch.optim.AdamW(network.parameters(), lr=learning_rate, weight_decay=1e-2)
    
    # scheduler
    scheduler = ReduceLROnPlateau(optimiser, mode='min', factor=0.5, patience=10, min_lr=1e-7)
    early_stop_patience = args.patience
    min_delta = 1e-4
    best_val_loss = float('inf')
    patience_counter = 0
    best_model_state = None

    # Define the tensorboard writer
    writer = SummaryWriter(os.path.join(run_dir, "tensorboard"))

    # define loss function
    loss_fn = EDMLoss()

    # single progress bar, SLURM-aware disable
    disable_pbar = 'SLURM_JOB_ID' in os.environ
    total_batches = num_epochs * len(dataloader_train)
    pbar = tqdm(total=total_batches,
                desc="Training",
                unit="batch",
                disable=disable_pbar,
                dynamic_ncols=True,
                miniters=50,
                mininterval=0.5)

    # train the model
    train_losses = []
    val_losses = []
    for step in range(num_epochs):
        pbar.set_description(f"Epoch {step+1}/{num_epochs}")

        epoch_loss = training_step(network, loss_fn, optimiser,
                                   dataloader_train, scaler, step,
                                   accum, writer, device=device, pbar=pbar)
        
        val_loss = validation_step(network, loss_fn, dataloader_val, device)
        scheduler.step(val_loss)

        writer.add_scalar("Loss/train", epoch_loss, step)
        writer.add_scalar("Loss/val", val_loss, step)

        train_losses.append(epoch_loss)
        val_losses.append(val_loss)
        print(f"Epoch {step+1}/{num_epochs} | Train Loss: {epoch_loss:.4f} | Val Loss: {val_loss:.4f} | LR: {optimiser.param_groups[0]['lr']:.2e}")

        if val_loss < best_val_loss - min_delta:
            best_val_loss = val_loss
            patience_counter = 0
            best_model_state = copy.deepcopy(
                network.module.state_dict() if isinstance(network, torch.nn.DataParallel)
                else network.state_dict())
            torch.save(best_model_state, ckpt_path)
        else:
            patience_counter += 1
            if patience_counter >= early_stop_patience:
                print(f"Early stopping triggered after {step+1} epochs.")
                break


    pbar.close()

    print(f"Best checkpoint (validation loss {best_val_loss:.4f}) saved to {ckpt_path}")
    save_record(args, best_val_loss=best_val_loss, epochs_run=len(val_losses))

    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label="Train Loss", linewidth=2)
    plt.plot(val_losses, label="Val Loss", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Diffusion Training and Validation Loss Curves")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(run_dir, "loss_curve.png"), dpi=300)
    plt.close()

    print(f"Loss curve and TensorBoard logs are in {run_dir}")

if __name__ == "__main__":
    main(parse_args())