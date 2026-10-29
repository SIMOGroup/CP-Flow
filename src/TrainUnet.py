import torch
from Dataset import UpscaleDatasetMeo
import matplotlib.pyplot as plt
from Network import UNet
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import os
import copy
from torch.optim.lr_scheduler import ReduceLROnPlateau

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

@torch.no_grad()
def sample_model(model, dataloader, device="cuda"):
    """
    Function for sampling the model.
    :param model: instance of the Unet class
    :param dataloader: data loader
    """
    model.eval()

    # Get n_images from the dataloader
    batch = next(iter(dataloader))
    images_input = batch["inputs"].to(device)
    coarse, fine = batch["coarse"], batch["fine"]
    condition_params = torch.stack(
        (batch["doy"].to(device),
         batch["hour"].to(device)), dim=1)
    residual = model(images_input, class_labels=condition_params)

    predicted = dataloader.dataset.residual_to_fine_image(
        residual.detach().cpu(), coarse)

    fig, ax = dataloader.dataset.plot_batch(coarse, fine, predicted)

    plt.subplots_adjust(wspace=0, hspace=0)
    base_error = torch.mean(torch.abs(fine - coarse))
    pred_error = torch.mean(torch.abs(fine - predicted))

    return (fig, ax), (base_error.item(), pred_error.item())

def main():
    batch_size = 32
    learning_rate = 3e-5
    num_epochs = 100
    accum = 2

    os.makedirs('./result_unet', exist_ok=True)
    os.makedirs('./model_final', exist_ok=True)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    # fixed 200x200 inputs: let cuDNN pick the fastest kernels; TF32 for fp32 matmuls
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    unet_model = UNet((200, 200), 7, 5, label_dim=2, use_diffuse=False)
    unet_model.to(device)

    # define the datasets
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

    # define the optimiser
    optimiser = torch.optim.AdamW(unet_model.parameters(), lr=learning_rate, weight_decay=1e-2)

    # Define the tensorboard writer
    writer = SummaryWriter("./run_unet")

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
    early_stop_patience = 15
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
            torch.save(best_model_state, "./model_final/unet_best.pt")
        else:
            patience_counter += 1
            if patience_counter >= early_stop_patience:
                print(f"Early stopping triggered after {step+1} epochs.")
                break

        if step % 5 == 0:
            (fig, ax), (base_error, pred_error) = sample_model(
                unet_model, dataloader_val, device=device)
            fig.savefig(f"./result_unet/{step}.png", dpi=300)
            plt.close(fig)

            writer.add_scalar("Error/base", base_error, step)
            writer.add_scalar("Error/pred", pred_error, step)

        if best_model_state is not None:
            torch.save(best_model_state, "./model_final/unet_best.pt")

    pbar.close()

    # Export best model for inference
    os.makedirs('./model_checkpoint', exist_ok=True)
    if best_model_state is not None:
        torch.save(best_model_state, "./model_final/unet.pt")
        print("UNet checkpoint saved to ./model_final/unet.pt")

    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label="Train Loss", linewidth=2)
    plt.plot(val_losses, label="Val Loss", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("UNet Training and Validation Loss Curves")
    plt.legend()
    plt.grid(True)
    plt.savefig("./result_unet/loss_curve_phys.png", dpi=300)
    plt.close()

    print("Training completed successfully.")
    print("Loss curve saved to ./result_unet/loss_curve_phys.png")
    print("TensorBoard logs are in ./run_unet (run: tensorboard --logdir ./run_unet)")

if __name__ == "__main__":
    main()