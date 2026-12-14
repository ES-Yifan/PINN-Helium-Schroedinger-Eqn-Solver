import numpy as np
import torch
from math import exp, sqrt

#MCMC Sampling and E_exp estimation

@torch.no_grad
def sample_after_solution(model, cfg, burn_in_after_adapt:int=5):
    """Metropolis-Hastings sampler on probability density |psi(r1, r2)|^2."""
    eps = torch.finfo(torch.get_default_dtype()).tiny
    log_p_of = lambda x: 2.0 * torch.log(torch.abs(model(x)).clamp_min(eps))
    step_size = cfg.mc_step_size

    x = (1.5 * cfg.principle_n / cfg.Z) * torch.randn(cfg.mc_walkers, 6, device=cfg.device)
    log_p = log_p_of(x)
    x_snaps = []

    for step in range(cfg.mc_burn_in_steps + cfg.mc_snaps * cfg.mc_thin):
        x_proposed = x + step_size * torch.randn_like(x)
        log_p_proposed = log_p_of(x_proposed)

        u = torch.rand_like(log_p)
        accept = (torch.log(u) < (log_p_proposed - log_p))

        x = torch.where(accept.unsqueeze(-1), x_proposed, x)
        log_p = torch.where(accept, log_p_proposed, log_p)

        #adaptive step size
        if step < cfg.mc_burn_in_steps - burn_in_after_adapt * cfg.mc_thin:
            acc = accept.float().mean().item()
            adapted_step_size = step_size * exp(cfg.mc_adaptive_rate * (acc - cfg.mc_target_acc))
            step_size = sorted(cfg.mc_step_size_boundaries + (adapted_step_size,))[1]
            continue

        if (step >= cfg.mc_burn_in_steps 
            and (step - cfg.mc_burn_in_steps) % cfg.mc_thin == 0):
            x_snaps.append(x.clone())

    x_all = torch.cat(x_snaps, dim=0)

    x_np = x_all.cpu().numpy()

    clouds = x_np.reshape(-1, 3)

    radial_pairs = np.linalg.norm(x_np.reshape(-1, 2, 3), axis=-1)

    return x_all, clouds, radial_pairs

def monte_carlo_energy(model, x_mc, chunk_size = 2048):
    """Evaluate Monte Carlo expectation value <E> in chunks with a relative node mask."""
    psi_list, Hpsi_list = [], []
    for chunk in torch.split(x_mc, chunk_size):
        psi_system = model.system(chunk)
        psi_list.append(psi_system.psi.detach())
        Hpsi_list.append(psi_system.Hpsi.detach())

    psi_mc = torch.cat(psi_list)
    H_psi_mc = torch.cat(Hpsi_list)

    mask = torch.abs(psi_mc) > 1e-5 * torch.abs(psi_mc).max()
    return (H_psi_mc[mask] / psi_mc[mask]).mean().item()