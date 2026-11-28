import torch
from Dataset import UpscaleDatasetMeo
import matplotlib.pyplot as plt
from Network import UNet
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import argparse
import json
import os
import copy
from torch.optim.lr_scheduler import ReduceLROnPlateau
from paths import ERA5_DIR, TARGET_DIR, MODEL_DIR, RUNS_DIR, CHECKPOINTS

def training_step(model, optimiser, data_loader, scaler, step, accum=4,
               writer=None, device="cuda", pbar=None):
    model.train()
    epoch_losses = []
    for i, batch in enumerate(data_loader):
        image_input = batch["inputs"].to(device)
        image_output = batch["targets"].to(device)
        day = batch["doy"].to(device)
        hour = batch["hour"].to(device)
        condition_params = torch.stack((day, hour), dim=1)

        land_mask = batch.get("land_mask", None)
        if land_mask is not None and land_mask.dim() > 2:
            land_mask = land_mask[0]  # (B,H,W) → (H,W); all batch elements identical
            
        with torch.amp.autocast(device_type='cuda'):
            model_out = model(image_input, class_labels=condition_params)
            err = (model_out - image_output).pow(2)
            if land_mask is not None:
                mask = land_mask.to(err.device).unsqueeze(0).unsqueeze(0)
                loss = err[mask.expand_as(err)].mean()
            else:
                loss = err.mean()

        # backpropagation
        scaler.scale(loss).backward()

        if (i + 1) % accum == 0:
            scaler.step(optimiser)
            scaler.update()
            optimiser.zero_grad(set_to_none=True)

        epoch_losses.append(loss.item())

        if pbar is not None:
            pbar.update(1)
            pbar.set_postfix_str(s=f"Loss: {loss.item():.4f}")

        if writer is not None:
            writer.add_scalar("Loss/train", loss.item(),
                                step * len(data_loader) + i)

    mean_loss = sum(epoch_losses) / len(epoch_losses)
    return mean_loss

@torch.no_grad()
def validation_step(model, data_loader, device="cuda"):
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
            land_mask = land_mask[0]  # (B,H,W) → (H,W); all batch elements identical
        with torch.amp.autocast(device_type='cuda'):
            model_out = model(image_input, class_labels=condition_params)
            err = (model_out - image_output).pow(2)
            if land_mask is not None:
                mask = land_mask.to(err.device).unsqueeze(0).unsqueeze(0)
                loss = err[mask.expand_as(err)].mean()
            else:
                loss = err.mean()
        epoch_losses.append(loss.item())
    return sum(epoch_losses) / len(epoch_losses)

def parse_args():
    p = argparse.ArgumentParser(description="Train the deterministic U-Net baseline")
    p.add_argument("--epochs", type=int, default=100, help="maximum epochs")
    p.add_argument("--patience", type=int, default=15, help="early stopping on the validation loss")
    p.add_argument("--batch_size", type=int, default=32, help="per step, before accumulation")
    p.add_argument("--accum", type=int, default=2, help="gradient accumulation steps")
    p.add_argument("--lr", type=float, default=3e-05)
    p.add_argument("--out", default=CHECKPOINTS["unet"], help="checkpoint name in MODEL_DIR")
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
    run_dir   = os.path.join(RUNS_DIR, "unet")
    ckpt_path = os.path.join(MODEL_DIR, args.out)

    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    # fixed 200x200 inputs: let cuDNN pick the fastest kernels; TF32 for fp32 matmuls
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    unet_model = UNet((200, 200), 7, 5, label_dim=2, use_diffuse=False)
    unet_model.to(device)

    # define the datasets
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

    scaler = torch.cuda.amp.GradScaler()

    # define the optimiser
    optimiser = torch.optim.AdamW(unet_model.parameters(), lr=learning_rate, weight_decay=1e-2)

    # Define the tensorboard writer
    writer = SummaryWriter(os.path.join(run_dir, "tensorboard"))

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

    scheduler = ReduceLROnPlateau(optimiser, mode='min', factor=0.5, patience=5, min_lr=1e-7)
    early_stop_patience = args.patience
    min_delta = 1e-4
    best_val_loss = float('inf')
    patience_counter = 0
    best_model_state = None

    # train the model
    train_losses = []
    val_losses = []
    for step in range(num_epochs):
        pbar.set_description(f"Epoch {step+1}/{num_epochs}")

        epoch_loss = training_step(unet_model, optimiser,
                                   dataloader_train, scaler, step,
                                   accum, writer, device=device, pbar=pbar)

        val_loss = validation_step(unet_model, dataloader_val, device=device)
        scheduler.step(val_loss)

        writer.add_scalar("Loss/train", epoch_loss, step)
        writer.add_scalar("Loss/val", val_loss, step)

        train_losses.append(epoch_loss)
        val_losses.append(val_loss)
        print(f"Epoch {step+1}/{num_epochs} | Train Loss: {epoch_loss:.4f} | Val Loss: {val_loss:.4f} | LR: {optimiser.param_groups[0]['lr']:.2e}")

        if val_loss < best_val_loss - min_delta:
            best_val_loss = val_loss
            patience_counter = 0
            best_model_state = copy.deepcopy(unet_model.state_dict())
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
    plt.title("UNet Training and Validation Loss Curves")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(run_dir, "loss_curve.png"), dpi=300)
    plt.close()

    print(f"Loss curve and TensorBoard logs are in {run_dir}")

if __name__ == "__main__":
    main(parse_args())