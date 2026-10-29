from Dataset import UpscaleDatasetMeo
import copy
import torch
import Network
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.tensorboard import SummaryWriter
from torch.optim.lr_scheduler import ReduceLROnPlateau
import os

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

@torch.no_grad()
def sample_model(model, dataloader, num_steps=40, sigma_min=0.002,
                 sigma_max=80, rho=7, S_churn=40, S_min=0,
                 S_max=float('inf'), S_noise=1, device="cuda"):

    batch = next(iter(dataloader))
    images_input = batch["inputs"].to(device)
    coarse, fine = batch["coarse"], batch["fine"]

    condition_params = torch.stack(
        (batch["doy"].to(device),
         batch["hour"].to(device)), dim=1)

    net = model.module if isinstance(model, torch.nn.DataParallel) else model
    sigma_min = max(sigma_min, net.sigma_min)
    sigma_max = min(sigma_max, net.sigma_max)

    init_noise = torch.randn((images_input.shape[0], 5, images_input.shape[2],
                              images_input.shape[3]),
                             dtype=torch.float64, device=device)

    # Time step discretization.
    step_indices = torch.arange(num_steps, dtype=torch.float64,
                                device=init_noise.device)
    t_steps = (sigma_max ** (1 / rho) + step_indices / (num_steps - 1)
               * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho
    t_steps = torch.cat([net.round_sigma(t_steps),
                         torch.zeros_like(t_steps[:1])])  # t_N = 0

    # Main sampling loop.
    x_next = init_noise.to(torch.float64) * t_steps[0]
    for i, (t_cur, t_next) in enumerate(zip(t_steps[:-1], t_steps[1:])): # 0, ..., N-1
        x_cur = x_next

        # Increase noise temporarily.
        gamma = min(S_churn / num_steps, np.sqrt(2) - 1) if S_min <= t_cur <= S_max else 0
        t_hat = net.round_sigma(t_cur + gamma * t_cur)
        x_hat = (x_cur + (t_hat ** 2 - t_cur ** 2).sqrt() * S_noise *
                 torch.randn_like(x_cur))

        # Euler step.
        denoised = model(x_hat, t_hat, images_input, condition_params).to(
            torch.float64)
        d_cur = (x_hat - denoised) / t_hat
        x_next = x_hat + (t_next - t_hat) * d_cur

        # Apply 2nd order correction.
        if i < num_steps - 1:
            denoised = model(x_next, t_next, images_input,
                             condition_params).to(torch.float64)
            d_prime = (x_next - denoised) / t_next
            x_next = x_hat + (t_next - t_hat) * (0.5 * d_cur + 0.5 * d_prime)

    predicted = dataloader.dataset.residual_to_fine_image(
        x_next.detach().cpu(), coarse)

    fig, ax = dataloader.dataset.plot_batch(coarse, fine, predicted)

    plt.subplots_adjust(wspace=0, hspace=0)
    base_error = torch.mean(torch.abs(fine - coarse))
    pred_error = torch.mean(torch.abs(fine - predicted))

    return (fig, ax), (base_error.item(), pred_error.item())

def main():
    batch_size = 32
    learning_rate = 1e-4
    num_epochs = 150
    accum = 2

    # Create output directories
    os.makedirs('./result_diffusion', exist_ok=True)
    os.makedirs('./model_final', exist_ok=True)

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
    era5_dir   = "/mnt/data/minhnn3/full_data"
    target_dir = "/mnt/data/minhnn3/target"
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
    early_stop_patience = 15
    min_delta = 1e-4
    best_val_loss = float('inf')
    patience_counter = 0
    best_model_state = None

    # Define the tensorboard writer
    writer = SummaryWriter("./run_diffusion")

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
            torch.save(best_model_state, "./model_final/diffusion_best.pt")
        else:
            patience_counter += 1
            if patience_counter >= early_stop_patience:
                print(f"Early stopping triggered after {step+1} epochs.")
                break

        if step % 5 == 0:
            (fig, _), (base_error, pred_error) = sample_model(network, dataloader_val, device=device)
            fig.savefig(f"./result_diffusion/{step}.png", dpi=300)
            plt.close(fig)

            writer.add_scalar("Error/base", base_error, step)
            writer.add_scalar("Error/pred", pred_error, step)

        # # save the model
        # if train_losses[-1] == min(train_losses):
        #     torch.save(network.state_dict(), f"./model_diffusion/{step}.pt")

        if best_model_state is not None:
            torch.save(best_model_state, "./model_final/diffusion_best.pt")

    pbar.close()

    # Export best model for inference
    os.makedirs('./model_checkpoint', exist_ok=True)
    if best_model_state is not None:
        torch.save(best_model_state, "./model_final/diffusion.pt")
        print("Diffusion checkpoint saved to ./model_final/diffusion.pt")

    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label="Train Loss", linewidth=2)
    plt.plot(val_losses, label="Val Loss", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Diffusion Training and Validation Loss Curves")
    plt.legend()
    plt.grid(True)
    plt.savefig("./result_diffusion/loss_curve_phys.png", dpi=300)
    plt.close()

    print("Training completed successfully.")
    print("Loss curve saved to ./result_diffusion/loss_curve_phys.png")
    print("TensorBoard logs are in ./run_diffusion (run: tensorboard --logdir ./run_diffusion)")

if __name__ == "__main__":
    main()