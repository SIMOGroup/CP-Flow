import torch
from Network import UNet, EDMPrecond, FMPrecond
from sampling import rk2_sampler, euler_sampler, one_step_sampler
import numpy as np
import matplotlib.pyplot as plt
from Dataset import UpscaleDatasetMeo

@torch.no_grad()
def sample_unet(input_batch, model, device, dataset):

    images_input = input_batch["inputs"].to(device)
    coarse, fine = input_batch["coarse"], input_batch["fine"]
    condition_params = torch.stack(
        (input_batch["doy"].to(device),
         input_batch["hour"].to(device)), dim=1)
    residual = model(images_input, class_labels=condition_params)
    predicted = dataset.residual_to_fine_image(residual.detach().cpu(), coarse)
    return coarse, fine, predicted

@torch.no_grad()
def sample_model_EDS(input_batch, model, device, dataset, num_steps=40,
                     sigma_min=0.002, sigma_max=80, rho=7, S_churn=40,
                     S_min=0, S_max=float('inf'), S_noise=1):

    images_input = input_batch["inputs"].to(device)
    coarse, fine = input_batch["coarse"], input_batch["fine"]
    condition_params = torch.stack(
        (input_batch["doy"].to(device),
         input_batch["hour"].to(device)), dim=1)

    sigma_min = max(sigma_min, model.sigma_min)
    sigma_max = min(sigma_max, model.sigma_max)

    init_noise = torch.randn((images_input.shape[0], 5, images_input.shape[2],
                              images_input.shape[3]),
                             dtype=torch.float64, device=device)

    # Time step discretization.
    step_indices = torch.arange(num_steps, dtype=torch.float64,
                                device=init_noise.device)
    t_steps = (sigma_max ** (1 / rho) + step_indices / (num_steps - 1)
               * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho
    t_steps = torch.cat([model.round_sigma(t_steps),
                         torch.zeros_like(t_steps[:1])])  # t_N = 0

    # Main sampling loop.
    x_next = init_noise.to(torch.float64) * t_steps[0]
    for i, (t_cur, t_next) in enumerate(zip(t_steps[:-1], t_steps[1:])): # 0, ..., N-1
        x_cur = x_next

        # Increase noise temporarily.
        gamma = min(S_churn / num_steps, np.sqrt(2) - 1) if S_min <= t_cur <= S_max else 0
        t_hat = model.round_sigma(t_cur + gamma * t_cur)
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

    predicted = dataset.residual_to_fine_image(
        x_next.detach().cpu(), coarse)

    return coarse, fine, predicted

@torch.no_grad()
def sample_flowmatching(input_batch, model, device, dataset, num_steps=25, sigma_p=1.0,
                        sampler="rk2"):
    """sampler='rk2' → 2*num_steps-1 NFE, sampler='euler' → num_steps NFE."""
    images_input = input_batch["inputs"].to(device)
    coarse, fine  = input_batch["coarse"], input_batch["fine"]
    labels = torch.stack((input_batch["doy"].to(device),
                          input_batch["hour"].to(device)), dim=1)
    x0 = sigma_p * torch.randn((images_input.shape[0], 5,
                                 images_input.shape[2], images_input.shape[3]), device=device)
    sample_fn = euler_sampler if sampler == "euler" else rk2_sampler
    pred_resid, _ = sample_fn(model, x0,
                              condition_img=images_input,
                              class_labels=labels,
                              sample_N=num_steps)
    predicted = dataset.residual_to_fine_image(pred_resid.detach().cpu().float(), coarse)
    return coarse, fine, predicted

@torch.no_grad()
def sample_distill(input_batch, model, device, dataset, num_steps=None,
                   t_realism=0.99, sigma_p=1.0):
    """t_realism=1.0 → high realism, t_realism=0.0 → high fidelity (matches OFTSR paper)."""
    images_input = input_batch["inputs"].to(device)
    coarse, fine  = input_batch["coarse"], input_batch["fine"]
    labels = torch.stack((input_batch["doy"].to(device),
                          input_batch["hour"].to(device)), dim=1)
    x0 = sigma_p * torch.randn((images_input.shape[0], 5,
                                 images_input.shape[2], images_input.shape[3]), device=device)
    pred_resid, _ = one_step_sampler(model, x0,
                                      condition_img=images_input,
                                      class_labels=labels,
                                      t_realism=t_realism)
    predicted = dataset.residual_to_fine_image(pred_resid.detach().cpu().float(), coarse)
    return coarse, fine, predicted

if __name__ == "__main__":
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    diff_model = EDMPrecond((80, 80), 12, 5, label_dim=2).to(device)
    diff_model.load_state_dict(torch.load("./model_checkpoint/diffusion.pt",
                                          map_location=device, weights_only=True))

    unet_model = UNet((80, 80), 7, 5, label_dim=2, use_diffuse=False).to(device)
    unet_model.load_state_dict(torch.load("./model_checkpoint/unet.pt",
                                          map_location=device, weights_only=True))

    fm_model = FMPrecond((80, 80), 12, 5, label_dim=2).to(device)
    fm_model.load_state_dict(torch.load("./model_checkpoint/teacher.pt",
                                        map_location=device))

    student_model = FMPrecond((80, 80), 12, 5, label_dim=2).to(device)
    student_model.load_state_dict(torch.load("./model_checkpoint/student.pt",
                                             map_location=device))

    data_dir = "/mnt/data/minhnn3/full_data/"
    dataset_test = UpscaleDatasetMeo(data_dir, year_start=2025, year_end=2026,
                                     constant_variables=["lsm", "z"])
    batch = dataset_test[0:4]

    models_to_test = [
        ("Diffusion",    diff_model,    lambda b, m: sample_model_EDS(b, m, device, dataset_test)),
        ("UNet",         unet_model,    lambda b, m: sample_unet(b, m, device, dataset_test)),
        ("Flow Matching", fm_model,     lambda b, m: sample_flowmatching(b, m, device, dataset_test)),
        ("Distill",      student_model, lambda b, m: sample_distill(b, m, device, dataset_test)),
    ]

    fig, axs = plt.subplots(len(models_to_test), 3, figsize=(12, 3 * len(models_to_test)))
    for row, (name, model, fn) in enumerate(models_to_test):
        coarse, fine, predicted = fn(batch, model)
        axs[row, 0].pcolormesh(coarse[0, 0])
        axs[row, 0].set_title(f"{name} — Coarse")
        axs[row, 1].pcolormesh(fine[0, 0])
        axs[row, 1].set_title(f"{name} — Fine")
        axs[row, 2].pcolormesh(predicted[0, 0])
        axs[row, 2].set_title(f"{name} — Predicted")

    plt.tight_layout()
    plt.show()