import numpy as np
import torch


def sample_after_solution(model, cfg):
    """Vectorized Metropolis-Hastings sampler drawing from |psi(r1, r2)|^2."""
    x = 2.0 * torch.randn(cfg.n_walkers, 6, device=cfg.device)
    log_p = 2.0 * torch.log(torch.abs(model(x)) + 1e-12)
    x_snaps, clouds, radial_pairs = [], [], []

    for step in range(cfg.burn_in + cfg.n_snaps * cfg.thin):
        x_prop = x + cfg.mc_step_size * torch.randn_like(x)
        log_p_prop = 2.0 * torch.log(torch.abs(model(x_prop)) + 1e-12)
        accept = torch.log(torch.rand_like(log_p)) < (log_p_prop - log_p)
        x = torch.where(accept.unsqueeze(-1), x_prop, x)
        log_p = torch.where(accept, log_p_prop, log_p)

        if step >= cfg.burn_in and (step - cfg.burn_in) % cfg.thin == 0:
            x_snaps.append(x.clone())
            x_np = x.cpu().numpy()
            clouds.append(np.concatenate([x_np[:, :3], x_np[:, 3:]], axis=0))
            r1_s = np.linalg.norm(x_np[:, :3], axis=-1)
            r2_s = np.linalg.norm(x_np[:, 3:], axis=-1)
            radial_pairs.append(np.stack([r1_s, r2_s], axis=-1))

    return torch.cat(x_snaps), np.concatenate(clouds, axis=0), np.concatenate(radial_pairs, axis=0)


def monte_carlo_energy(model, x_mc):
    """Evaluate Monte Carlo expectation value <E> away from float32 near-zero nodes"""
    psi_mc, H_psi_mc = model.psi_and_Hpsi(x_mc)
    mask = torch.abs(psi_mc) > 1e-5
    E_mc = (H_psi_mc[mask] / psi_mc[mask]).detach().mean().item()
    return E_mc
