import numpy as np
import torch


def sample_after_solution(model, cfg):
    """Vectorized Metropolis-Hastings sampler drawing from |psi(r1, r2)|^2."""
    tiny = torch.finfo(torch.get_default_dtype()).tiny
    x = (1.5 / cfg.Z) * torch.randn(cfg.n_walkers, 6, device=cfg.device)
    log_p = 2.0 * torch.log(torch.abs(model(x)).clamp_min(tiny))
    x_snaps, clouds, radial_pairs = [], [], []

    for step in range(cfg.burn_in + cfg.n_snaps * cfg.thin):
        x_prop = x + cfg.mc_step_size * torch.randn_like(x)
        log_p_prop = 2.0 * torch.log(torch.abs(model(x_prop)).clamp_min(tiny))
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


def monte_carlo_energy(model, x_mc, chunk_size = 2048):
    """Evaluate Monte Carlo expectation value <E> in chunks with a relative node mask."""
    psi_list, Hpsi_list = [], []
    for chunk in torch.split(x_mc, chunk_size):
        psi_c, Hpsi_c, _ = model.psi_Hpsi_psiHpsi(chunk, create_graph=False)
        psi_list.append(psi_c.detach())
        Hpsi_list.append(Hpsi_c.detach())

    psi_mc = torch.cat(psi_list)
    H_psi_mc = torch.cat(Hpsi_list)

    mask = torch.abs(psi_mc) > 1e-5 * torch.abs(psi_mc).max()
    return (H_psi_mc[mask] / psi_mc[mask]).mean().item()

