import torch
from reference_values import EPS
import torch.nn.functional as F
import torch.distributions as D

class AdaptiveGamma(D.MixtureSameFamily):
    """Dual-scale Gamma mixture adapting to nuclear charge Z and shell n."""
    def __init__(self, Z, principle_n, core_prob, shape = 3.0, device: torch.device | None = None):
        beta_c = 1.5 * Z
        beta_h = max(0.5 * (Z - 1.0) / principle_n, 0.15)

        dtype = torch.get_default_dtype()
        device = device or torch.get_default_device()

        mix = D.Categorical(
            probs=torch.tensor([core_prob, 1.0 - core_prob], device=device, dtype=dtype)
        )
        comp = D.Gamma(
            concentration=torch.tensor([shape, shape], device=device, dtype=dtype),
            rate=torch.tensor([beta_c, beta_h], device=device, dtype=dtype),
        )
        super().__init__(mix, comp)
        self.name = "AdaptiveGamma"


def pinn_sample(cfg, eps=EPS):
    """Sample 6D collocation points and return unnormalized log importance weights."""
    coords = []
    log_w = torch.zeros(cfg.batch_size, device=cfg.device)

    for _ in range(2):
        #radial
        r = cfg.radial_distribution.sample((cfg.batch_size, 1)).to(cfg.device)
        #angular
        direction = torch.randn(cfg.batch_size, 3, device=cfg.device)
        direction = direction / (torch.linalg.norm(direction, dim=-1, keepdim=True) + eps)
        coords.append(r * direction)

        log_p_r = cfg.radial_distribution.log_prob(r).squeeze(-1)
        log_w = log_w + 2.0 * torch.log(r.squeeze(-1) + EPS) - log_p_r

    return torch.cat(coords, dim=-1), log_w


def rescale(psi, Fpsi, psiFpsi, log_w, eps=EPS):
    "rescale to make psi_max = 1. return[-1] is w_eff instead of log_w "
    psi_scale = psi.detach().abs().max() + eps
    psi_n, Fpsi_n, psi_nFpsi_n = psi / psi_scale, Fpsi / psi_scale, psiFpsi / psi_scale**2

    log_scale = (log_w + torch.log(psi_n.detach()**2.0 + eps)).max()
    w_eff = torch.exp(log_w - log_scale)
    
    return psi_n, Fpsi_n, psi_nFpsi_n, w_eff


# Residual loss--------------------------------------------------

def rms_loss(psi_sys, E, eps=EPS):
    """Normalise by batch RMS of psi for scale invariance and zero-division safety at nodes"""
    psi, Hpsi = psi_sys[0], psi_sys[1]
    rms = torch.sqrt(torch.mean(psi**2.0) + eps)
    residual = (Hpsi - E * psi) / rms
    loss = F.huber_loss(residual, torch.zeros_like(residual))
    return loss


def weighted_rms_loss(psi_sys, E, eps=EPS):
    """Compute weighted RMS-normalized Huber residual"""
    psi, Hpsi, w = psi_sys[0], psi_sys[1], psi_sys[-1]
    rms = torch.sqrt(torch.sum(w * psi**2.0) + eps)
    weighted_res = torch.sqrt(w) * (Hpsi - E * psi) / rms
    return torch.sum(F.huber_loss(weighted_res, torch.zeros_like(weighted_res), reduction="none"))


# Variational loss------------------------------------------------


rayleigh_grad = (lambda psi, Hpsi, H_exp, w, norm: 
                2.0 * torch.sum(w * psi * (Hpsi.detach() - H_exp * psi.detach())) / norm.detach())


def rayleigh_loss(psi_sys, E, improved_grad=True, eps=EPS):
    """Minimize the Rayleigh quotient <H> while tracking E with the expectation value."""
    psi, Hpsi, w = psi_sys[0], psi_sys[1], psi_sys[-1]
    norm = torch.sum(w * psi**2.0) + eps
    H_exp = torch.sum(w * psi * Hpsi) / norm
    H_exp_detach = H_exp.detach()
    if not improved_grad:
        return H_exp + (E - H_exp_detach)**2.0
    return rayleigh_grad(psi, Hpsi, H_exp_detach, w, norm) + (E - H_exp_detach)**2.0


def dirichlet_loss(psi_sys, E, eps=EPS):
    psi, psiHpsi, w = psi_sys[0], psi_sys[2], psi_sys[-1]
    H_exp = torch.sum(w * psiHpsi) / (torch.sum(w * psi**2.0) + eps)
    return H_exp + (E - H_exp.detach())**2.0


# Hybrid ---------------------------------------------------------


def hybrid_loss(psi_sys, E, residual_importance=0.2, eps=EPS):
    """Combine variational Rayleigh quotient with weighted Huber PDE residual."""
    psi, Hpsi, w = psi_sys[0], psi_sys[1], psi_sys[-1]
    norm = torch.sum(w * psi**2.0) + eps
    with torch.no_grad():
        H_exp = torch.sum(w * psi * Hpsi) / norm

    rayleigh_term = H_exp + rayleigh_grad(psi, Hpsi, H_exp, w, norm)

    weighted_res = torch.sqrt(w) * (Hpsi - E * psi) / torch.sqrt(norm)
    res_term = torch.sum(F.huber_loss(weighted_res, torch.zeros_like(weighted_res), reduction="none"))

    return rayleigh_term + residual_importance * res_term


# Orthogonal loss


def ortho_loss(psi0_system, psi1_system, eps=EPS):
    """Compute normalised squared overlap. """
    p0, p1 = psi0_system[0], psi1_system[0]
    w0, w1 = psi0_system[-1], psi1_system[-1]
    w01 = torch.sqrt(w0 * w1)

    den0 = torch.sum(w0 * p0**2.0) + eps
    den1 = torch.sum(w1 * p1**2.0) + eps
    den01 = torch.sum(w01 * p0 * p1)

    return (den01**2.0) / (den0 * den1)