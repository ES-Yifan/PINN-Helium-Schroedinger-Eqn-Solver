import torch
from reference_values import *
import torch.nn.functional as F
import torch.distributions as D

class AdaptiveGamma(D.MixtureSameFamily):
    """Dual-scale Gamma mixture adapting to nuclear charge Z and shell n."""
    def __init__(self, Z, principle_n, core_prob, shape = 3.0, device: torch.device | None = None):
        beta_c = 1.5 * Z
        beta_h = max(0.5 * (Z - 1.0) / principle_n, 0.15)

        dtype = torch.get_default_dtype()
        mix = D.Categorical(
            probs=torch.tensor([core_prob, 1.0 - core_prob], device=device, dtype=dtype)
        )
        comp = D.Gamma(
            concentration=torch.tensor([shape, shape], device=device, dtype=dtype),
            rate=torch.tensor([beta_c, beta_h], device=device, dtype=dtype),
        )
        super().__init__(mix, comp)


def pinn_sample(cfg):
    """Sample 6D collocation points and return weights"""
    coords = []
    log_w = torch.zeros(cfg.batch_size, device=cfg.device)

    for _ in range(2):
        #radial
        r = cfg.radial_distribution.sample((cfg.batch_size, 1)).to(cfg.device)
        #angular
        direction = torch.randn(cfg.batch_size, 3, device=cfg.device)
        direction = direction / (torch.linalg.norm(direction, dim=-1, keepdim=True) + EPS)
        coords.append(r * direction)

        log_p_r = cfg.radial_distribution.log_prob(r).squeeze(-1)
        log_w = log_w + 2.0 * torch.log(r.squeeze(-1) + EPS) - log_p_r
    
    log_w = log_w - torch.logsumexp(log_w, dim=0)
    weights = torch.exp(log_w)
    return torch.cat(coords, dim=-1), weights



def rms_loss(psi, Hpsi, E, weights, eps=EPS):
    """Normalise by batch RMS(psi) for scale invariance and zero-division safety at nodes"""
    rms = torch.sqrt(torch.mean(psi**2) + eps)
    residual = (Hpsi - E * psi) / rms
    loss = F.huber_loss(residual, torch.zeros_like(residual))

    return loss


def rayleigh_loss(psi, Hpsi, E, weights, eps=EPS):
    H_exp = torch.sum(weights * psi * Hpsi) / (torch.sum(weights* psi  ** 2) + eps)
    residual = H_exp - E
    loss = F.huber_loss(residual, torch.zeros_like(residual))

    return loss

def ortho_loss(psi0, psi1, weights, eps=EPS):
    psi0_psi1 = torch.sum(weights * psi1 * psi0)
    psi1_psi1 = torch.sum(weights * psi1 ** 2) + eps
    psi0_psi0 = torch.sum(weights * psi0 ** 2) + eps
    loss = psi0_psi1**2/(psi0_psi0*psi1_psi1)
    return loss