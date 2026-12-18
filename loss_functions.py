import torch
from reference_values import EPS
import torch.nn.functional as F
from dataclasses import dataclass
from functools import cached_property

from algebra_and_physics import H, Pos

torch.set_default_dtype(torch.float64)



huber = lambda res: 1024.0 * F.huber_loss(res, torch.zeros_like(res), reduction="mean")
mean = lambda x: 32.0 * torch.mean(32.0 * x)

# 1024 and 32*32 are to keep the results of older versions which use non-reduced huber_loss with default batch_size=1024





@dataclass
class Psi:
    psi: torch.Tensor
    r: Pos
    V: torch.Tensor

    def rescale(self, eps=EPS):
        psi_max = self.psi.detach().abs().max() + eps
        psi_n = self.psi / psi_max

        with torch.no_grad():
            log_scale = (self.r.log_w + torch.log(psi_n**2 + eps)).max() 
            w = torch.exp(self.r.log_w - log_scale)

        self.psi = psi_n
        self.w = w

    def __post_init__(self, eps=EPS):
        if self.r.log_w is not None:
            self.rescale(eps)

            self.ms = mean(self.w * self.psi**2) + eps
            self.rms = torch.sqrt(self.ms)


    @cached_property
    def Hpsi(self):    
        lap= self.r.DD(self.psi)
        return H(self.psi, self.V, lap)

    @cached_property
    def psiHpsi(self):
        minus_squared_grad = self.r.minus_squared_D(self.psi)
        return H(self.psi**2, self.V, minus_squared_grad)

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

        inprod01 = mean(torch.sqrt(w0 * w1) * (p0 * p1))

        return (inprod01**2) / (psi0.ms * psi1.ms + eps)
        #additional eps is added despite the original one in .ms