import torch
from algebra_and_physics import Pos, Psi

torch.set_default_dtype(torch.float64)


#MCMC Sampling and E_exp estimation

@torch.no_grad()
def sample_after_solution(model, cfg, burn_in_after_adapt: int = 5):
    """Metropolis-Hastings sampler on probability density |psi(r1, r2)|^2."""
    eps = torch.finfo(torch.get_default_dtype()).tiny
    log_p_of = lambda x: 2.0 * torch.log(torch.abs(model(Pos(x))).clamp_min(eps))

    x = (cfg.principle_n**2 / cfg.Z) * torch.randn(cfg.mc_walkers, 6, device=cfg.device)
    log_p = log_p_of(x)
    x_snaps = []
    step_size = torch.tensor(cfg.mc_step_size, device=cfg.device, dtype=x.dtype)
    min_step, max_step = sorted(cfg.mc_step_size_boundaries)

    for step in range(cfg.mc_burn_in_steps + cfg.mc_snaps * cfg.mc_thin):
        x_proposed = x + step_size * torch.randn_like(x)
        log_p_proposed = log_p_of(x_proposed)

        u = torch.rand_like(log_p)
        accept = (torch.log(u) < (log_p_proposed - log_p))

        x = torch.where(accept.unsqueeze(-1), x_proposed, x)
        log_p = torch.where(accept, log_p_proposed, log_p)

        #adaptive step size
        if step < cfg.mc_burn_in_steps - burn_in_after_adapt * cfg.mc_thin:
            acc = accept.to(x.dtype).mean()
            adapted_step_size = step_size * torch.exp(cfg.mc_adaptive_rate * (acc - cfg.mc_target_acc))
            step_size = adapted_step_size.clamp(min=min_step, max=max_step)
            continue

        if (step >= cfg.mc_burn_in_steps 
            and (step - cfg.mc_burn_in_steps) % cfg.mc_thin == 0):
            x_snaps.append(x.clone())
            
    x_all = torch.cat(x_snaps, dim=0)

    r_all = Pos(x_all, eps=0.0)

    clouds = x_all.reshape(-1, 3)

    radial_pairs = r_all.radii[...,:2]

    return x_all, clouds.cpu().numpy(), radial_pairs.cpu().numpy()

def monte_carlo_energy(model, x_mc, chunk_size = 2048):
    """Evaluate Monte Carlo expectation value <E> in chunks with a relative node mask."""
    psi_list, Hpsi_list = [], []
    for chunk in torch.split(x_mc, chunk_size):
        psi_system = Psi(model, model.V, Pos(chunk))
        psi_list.append(psi_system.psi.detach())
        Hpsi_list.append(psi_system.Hpsi.detach())

    psi_mc = torch.cat(psi_list)
    H_psi_mc = torch.cat(Hpsi_list)

    mask = torch.abs(psi_mc) > 1e-5 * torch.abs(psi_mc).max()
    return (H_psi_mc[mask] / psi_mc[mask]).mean().item()