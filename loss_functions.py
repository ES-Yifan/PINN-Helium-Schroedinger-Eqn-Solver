import torch
from reference_values import EPS
import torch.nn.functional as F
from dataclasses import dataclass

from algebra_and_physics import H

torch.set_default_dtype(torch.float64)



huber = lambda res: 1024.0 * F.huber_loss(res, torch.zeros_like(res), reduction="mean")
mean = lambda x: 32.0 * torch.mean(32.0 * x)

# 1024 and 32*32 are to keep the results of older versions which use non-reduced huber_loss with default batch_size=1024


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
    V: torch.Tensor
    lap: torch.Tensor
    minus_squared_grad: torch.Tensor = 0.0
    log_w: torch.Tensor | None = None

    def __post_init__(self, eps=EPS):
        self.Hpsi = H(self.psi, self.V, self.lap)
        self.psiHpsi = H(self.psi**2, self.V, self.minus_squared_grad)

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
            H_exp = mean(self.Hpsi * self.psi * self.w) / self.ms   
            # don't know why accuracy deteriorates when psi*Hpsi is replaced w/ psiHpsi
            dHexp_dpsi = 2.0 * self.w * (self.Hpsi - H_exp * self.psi) / self.ms   
        return (H_exp, mean(self.psi * dHexp_dpsi))
    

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

        inprod00 = mean(w0 * p0**2) + eps
        inprod11 = mean(w1 * p1**2) + eps
        inprod01 = mean(w01 * p0 * p1)

        return (inprod01**2) / (inprod00 * inprod11)