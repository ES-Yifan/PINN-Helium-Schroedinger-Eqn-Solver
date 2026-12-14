import torch
from reference_values import EPS
import torch.nn.functional as F
import torch.distributions as D
from dataclasses import dataclass


huber = lambda res: 1024.0 * F.huber_loss(res, torch.zeros_like(res), reduction="mean")
mean = lambda x: 32.0 * torch.mean(32.0 * x)

# 1024 and 32*32 are to keep the results of older versions which use non-reduced huber_loss with default batch_size=1024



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

    log_scale = (log_w + torch.log(psi_n.detach()**2 + eps)).max()
    w_eff = torch.exp(log_w - log_scale)
    
    return psi_n, Fpsi_n, psi_nFpsi_n, w_eff


@dataclass
class Psi:
    psi: torch.Tensor
    Hpsi: torch.Tensor
    psiHpsi: torch.Tensor = 0.0
    log_w: torch.Tensor = None

    def __post_init__(self, eps=EPS):
        if self.log_w is not None:
            self.psi, self.Hpsi, self.psiHpsi, self.w = rescale(
            self.psi, self.Hpsi, self.psiHpsi, self.log_w, eps)
            self.ms = mean(self.w * self.psi**2) + eps
            self.rms = torch.sqrt(self.ms)

#Loss functions:

    # Residual loss--------------------------------------------------

    def rms_loss(self, E, eps=EPS):
        """Normalise by batch RMS of psi for scale invariance"""
        unweighted_rms = torch.sqrt(mean(self.psi**2)+eps)
        residual = (self.Hpsi - E * self.psi) / unweighted_rms
        loss = huber(residual)
        return loss


    def weighted_rms_loss(self, E):
        """Compute weighted RMS-normalised Huber residual"""
        return huber(torch.sqrt(self.w) * (self.Hpsi - E * self.psi) / self.rms)


    # Variational loss------------------------------------------------

                    
    def __rayl_grad(self):
        """
        used d_theta(-<psi|DD|psi>/<psi|psi>) 
            = d_theta(SUM w(Dpsi/psi)^2)
            = 2 SUM wDpsi/psi(dDpsi/psi-Dpsidpsi/psi^2)
            = ..."""
        with torch.no_grad():
            H_exp = mean(self.w * self.psi * self.Hpsi) / self.ms   
            # don't know why accuracy deteriorates when psi*Hpsi is replaced w/ psiHpsi
        return (H_exp,
                2.0 * mean(self.w * self.psi * (self.Hpsi.detach() - H_exp * self.psi.detach())) 
                    / self.ms.detach())

    def rayleigh_loss(self, E, improved_grad=True):
        """Minimize the Rayleigh quotient <H> while tracking E with the expectation value."""
        if improved_grad:
            H_exp, rayleigh_grad = self.__rayl_grad()
            return rayleigh_grad + (E - H_exp)**2.0
        H_exp = mean(self.w * self.psi * self.Hpsi) / self.ms
        if not improved_grad:
            return H_exp + (E - H_exp.detach())**2

    def dirichlet_loss(self, E):
        "Rayleigh loss with <H> re-expressed as SUM w*psiHpsi.""\n" 
        "has become useless after rayleigh_loss/hybrid_loss has built-in improved gradient based on the same principle"
        "but with a more complete mathematical derivation"
        H_exp = mean(self.w * self.psiHpsi) / self.ms
        return H_exp + (E - H_exp.detach())**2


    # Hybrid ---------------------------------------------------------


    def hybrid_loss(self, E, residual_importance=0.2):
        """Combine variational Rayleigh quotient with weighted Huber PDE residual."""
        H_exp, rayleigh_grad = self.__rayl_grad()

        rayleigh_term = H_exp + rayleigh_grad

        res_term = self.weighted_rms_loss(E)

        return rayleigh_term + residual_importance * res_term


    # Orthogonal loss


    def __mul__(psi0, psi1, eps=EPS):
        """Compute normalised squared overlap. """
        p0, p1 = psi0.psi, psi1.psi
        w0, w1 = psi0.w, psi1.w
        w01 = torch.sqrt(w0 * w1)

        den0 = mean(w0 * p0**2) + eps
        den1 = mean(w1 * p1**2) + eps
        den01 = mean(w01 * p0 * p1)

        return (den01**2) / (den0 * den1)