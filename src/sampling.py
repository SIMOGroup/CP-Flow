"""ODE samplers for rectified flow-matching.

Conventions
-----------
  t = 0  →  noise  (x0)
  t = T  →  clean  (x1, i.e. the fine-scale residual)
  velocity model:  v_θ(x_t, t, condition, labels)
  Euler update:    x_{t+dt} = x_t + v · dt

Three samplers
--------------
  one_step_sampler  – single NFE (distilled student)
  euler_sampler     – uniform Euler, N steps (1st order)
  rk2_sampler       – 2nd-order RK (midpoint / ralston / heun)
"""

import numpy as np
import torch

def _build_timesteps(sample_N, T, eps, rho, device):
    """Uniform (rho=1) or power-law spaced schedule from eps → T.
    rho < 1 → more steps near T (clean)
    rho > 1 → more steps near eps (noisy)
    """
    idx = torch.arange(sample_N + 1, device=device, dtype=torch.float64)
    if rho == 1.0:
        return eps + idx / sample_N * (T - eps)
    return (eps ** rho + idx / sample_N * (T ** rho - eps ** rho)) ** (1.0 / rho)

def _t_batch(val, B, device):
    return torch.full((B,), float(val), device=device)

@torch.no_grad()
def one_step_sampler(model, x0, condition_img=None, class_labels=None,
                     t_realism: float = 0.99,
                     T: float = 1.0, eps: float = 1e-3):
    """Single-NFE inference using the distilled one-step student.

    t_realism controls the fidelity-realism trade-off (OFTSR Fig. 5):
        ~1.0  →  high realism    (perceptually sharp, lower pixel fidelity)
        ~0.0  →  high fidelity   (closer to the LR input, higher PSNR)
    """
    t = _t_batch(t_realism, x0.shape[0], x0.device)
    v = model(x0, t, condition_img=condition_img, class_labels=class_labels)
    x1 = x0 + (T - eps) * v
    return x1, 1

@torch.no_grad()
def euler_sampler(model, x0, condition_img=None, class_labels=None,
                  sample_N: int = 25, T: float = 1.0, eps: float = 1e-3,
                  progress: bool = False):
    """Uniform Euler discretisation from eps → T (1st-order ODE integrator)."""
    x = x0
    dt = (T - eps) / sample_N
    B, device = x.shape[0], x.device

    steps = range(sample_N)
    if progress:
        from tqdm.auto import tqdm
        steps = tqdm(steps, desc="euler")

    for i in steps:
        num_t = eps + i * dt
        t = _t_batch(num_t, B, device)
        v = model(x, t, condition_img=condition_img, class_labels=class_labels)
        x = x + v * dt

    return x, sample_N

@torch.no_grad()
def rk2_sampler(model, x0, condition_img=None, class_labels=None,
                sample_N: int = 25, T: float = 1.0, eps: float = 1e-3,
                rho: float = 1.0, rk2_r: float = 0.5,
                progress: bool = False):
    """Generic 2nd-order Runge-Kutta ODE sampler.

    rk2_r selects the method:
        0.5   → midpoint  (default)
        2/3   → Ralston
        1.0   → Heun
    """
    x = x0
    B, device = x.shape[0], x.device
    ts = _build_timesteps(sample_N, T, eps, rho, device)

    steps = range(sample_N)
    if progress:
        from tqdm.auto import tqdm
        steps = tqdm(steps, desc="rk2")

    for i in steps:
        t_cur  = float(ts[i])
        t_next = float(ts[i + 1])
        dt = t_next - t_cur

        t = _t_batch(t_cur, B, device)
        v = model(x, t, condition_img=condition_img, class_labels=class_labels)

        if i == sample_N - 1:
            x = x + v * dt          # last step: plain Euler
        else:
            x2 = x + rk2_r * v * dt
            t2 = _t_batch(rk2_r * t_next + (1.0 - rk2_r) * t_cur, B, device)
            v2 = model(x2, t2, condition_img=condition_img, class_labels=class_labels)
            v_prime = v + (1.0 / (2.0 * rk2_r)) * (v2 - v)
            x = x + v_prime * dt

    return x, sample_N * 2 - 1

@torch.no_grad()
def rk45_sampler(model, x0, condition_img=None, class_labels=None,
                 T: float = 1.0, eps: float = 1e-3,
                 rtol: float = 1e-5, atol: float = 1e-5):
    """Adaptive RK45 ODE sampler (Dormand-Prince) via torchdiffeq — runs on GPU.

    NFE is determined automatically by the error tolerance.
    This is the reference solver used in the OFTSR paper.
    """
    from torchdiffeq import odeint

    shape  = x0.shape
    device = x0.device
    nfe_counter = [0]

    def ode_func(t, x):
        nfe_counter[0] += 1
        vec_t = t.expand(shape[0])
        return model(x, vec_t, condition_img=condition_img,
                     class_labels=class_labels)

    t_span = torch.tensor([eps, T], device=device)
    sol = odeint(ode_func, x0, t_span, method='dopri5', rtol=rtol, atol=atol)
    return sol[-1], nfe_counter[0]

def get_sampler(name: str):
    """Return a sampler function by name.

    Valid names: 'one_step', 'euler', 'rk2' / 'midpoint' / 'ralston' / 'heun' / 'rk45'.
    """
    name = name.lower()
    if name == "one_step":
        return one_step_sampler
    if name == "euler":
        return euler_sampler
    if name in ("rk2", "midpoint", "ralston", "heun"):
        return rk2_sampler
    if name == "rk45":
        return rk45_sampler
    raise ValueError(f"Unknown sampler: '{name}'. "
                     f"Choose from: one_step, euler, rk2, midpoint, ralston, heun, rk45.")
