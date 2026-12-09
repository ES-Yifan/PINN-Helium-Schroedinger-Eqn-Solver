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


def pinn_sample(cfg):
    """Sample 6D collocation points and return unnormalized log importance weights."""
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

    return torch.cat(coords, dim=-1), log_w


def rescale(psi, Fpsi, psiFpsi, log_w, eps=EPS):
    psi_scale = psi.detach().abs().max() + eps
    psi_n, Fpsi_n, psi_nFpsi_n = psi / psi_scale, Fpsi / psi_scale, psiFpsi / psi_scale**2

    log_scale = (log_w + torch.log(psi_n.detach()**2 + eps)).max()
    w_eff = torch.exp(log_w - log_scale)
    
    return psi_n, Fpsi_n, psi_nFpsi_n, w_eff


# Residual loss--------------------------------------------------

def rms_loss(psi, Hpsi, psiHpsi, w, E, eps=EPS):
    """Normalise by batch RMS of psi for scale invariance and zero-division safety at nodes"""
    rms = torch.sqrt(torch.mean(psi**2) + eps)
    residual = (Hpsi - E * psi) / rms
    loss = F.huber_loss(residual, torch.zeros_like(residual))
    return loss


def weighted_rms_loss(psi, Hpsi, psiHpsi, w, E, eps=EPS):
    """Compute weighted RMS-normalized Huber residual stabilized in log space."""
    rms = torch.sqrt(torch.sum(w * psi**2) + eps)
    weighted_res = torch.sqrt(w) * (Hpsi - E * psi) / rms
    return torch.sum(F.huber_loss(weighted_res, torch.zeros_like(weighted_res), reduction="none"))

# Variational loss------------------------------------------------

def rayleigh_loss(psi, Hpsi, psiHpsi, w, E, eps=EPS):
    """Minimize the Rayleigh quotient <H> while tracking E with the expectation value."""
    H_exp = torch.sum(w * psi * Hpsi) / (torch.sum(w * psi**2) + eps)
    return H_exp + (E - H_exp.detach())**2


def dirichlet_loss(psi, Hpsi, psiHpsi, w, E, eps=EPS):
    H_exp = torch.sum(w * psiHpsi) / (torch.sum(w * psi**2) + eps)
    return H_exp + (E - H_exp.detach())**2

# Hybrid ---------------------------------------------------------

def hybrid_loss(psi, Hpsi, psiHpsi, w, E, lam=0.2, eps=EPS):
    """Combine variational Rayleigh quotient with weighted Huber PDE residual."""
    norm = torch.sum(w * psi**2) + eps
    H_exp = torch.sum(w * psi * Hpsi) / norm

    var_grad = 2.0 * torch.sum(w * psi * (Hpsi - H_exp * psi).detach()) / norm.detach()
    energy_term = H_exp.detach() + var_grad

    weighted_res = torch.sqrt(w) * (Hpsi - E * psi) / torch.sqrt(norm)
    res_term = torch.sum(F.huber_loss(weighted_res, torch.zeros_like(weighted_res), reduction="none"))

    return energy_term + lam * res_term



# Orthogonal loss

def ortho_loss(psi0, psi1, log_w, eps=EPS):
    """Compute normalised squared overlap stabilised in log space."""
    p0 = psi0 / (psi0.detach().abs().max() + eps)
    p1 = psi1 / (psi1.detach().abs().max() + eps)

    log_s0 = (log_w + torch.log(p0.detach()**2 + eps)).max()
    log_s1 = (log_w + torch.log(p1.detach()**2 + eps)).max()

    w0 = torch.exp(log_w - log_s0)
    w1 = torch.exp(log_w - log_s1)
    w01 = torch.exp(log_w - 0.5 * (log_s0 + log_s1))

    num = torch.sum(w01 * p0 * p1)
    den0 = torch.sum(w0 * p0**2) + eps
    den1 = torch.sum(w1 * p1**2) + eps
    return (num**2) / (den0 * den1)