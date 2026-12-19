import torch
import torch.nn.functional as F
from copy import copy
from dataclasses import dataclass
from functools import cached_property
from collections.abc import Callable

from reference_values import EPS


torch.set_default_dtype(torch.float64)



class Pos:
    index = {1: 0, 2: 1, 12: 2}

    def __init__(self, x: torch.Tensor, log_w = None, eps=EPS):

        self.x = x.detach().requires_grad_(True)
        self.log_w = log_w

        v1, v2 = self.x.chunk(2, dim=-1)
        # shape: (N, 3, D)
        self.vecs = torch.stack([v1, v2, v2 - v1], dim=-2)
        # shape: (N, 3)
        self.radii = torch.linalg.norm(self.vecs, dim=-1).clamp_min(eps)

    def __call__(self, key: int):
        return self.radii[..., self.index[key]]

    def __getitem__(self, key: int):
        return self.vecs[..., self.index[key], :]

    def swap(self):
        new = copy(self)
        new.vecs = self.vecs[..., [1, 0, 2], :]
        new.radii = self.radii[..., [1, 0, 2]]
        return new

    __invert__ = swap

    def D(self, psi, create_graph=True):
        return torch.autograd.grad(psi.sum(), self.x, create_graph=create_graph)[0]

    def DD(self, psi, create_graph=True):
        grad_psi = self.D(psi)
        lap_psi  = torch.zeros_like(psi)

        for k in range(6):
            lap_psi = lap_psi + torch.autograd.grad(
                grad_psi[:, k].sum(), self.x, create_graph=create_graph, retain_graph=(create_graph or k < 5)
            )[0][:, k]

        return lap_psi

    def minus_squared_D(self, psi):
        grad_psi = torch.autograd.grad(psi.sum(), self.x, create_graph=True)[0]
        return -grad_psi.pow(2).sum(dim=-1)



@dataclass
class Psi:
    psi_at: Callable[[Pos], torch.Tensor]
    V_at: Callable[[Pos], torch.Tensor]
    r: Pos

    def __post_init__(self):
        self.psi = self.psi_at(self.r)

    @cached_property
    def V(self):
        return self.V_at(self.r)    

    @cached_property
    def Hpsi(self):    
        lap= self.r.DD(self.psi)
        return H(self.psi, self.V, lap)

    @cached_property
    def psiHpsi(self):
        minus_squared_grad = self.r.minus_squared_D(self.psi)
        return H(self.psi**2, self.V, minus_squared_grad)


    def rescale(self, eps=EPS):
        """rescale psi to keep max(psi) to 1.0, and introduce .w property"""
        psi_max = self.psi.detach().abs().max() + eps
        psi_n = self.psi / psi_max

        with torch.no_grad():
            log_scale = (self.r.log_w + torch.log(psi_n**2 + eps)).max() 
            w = torch.exp(self.r.log_w - log_scale)

        self.psi = psi_n
        self.w = w

        #remove cache
        self.__dict__.pop("Hpsi", None)
        self.__dict__.pop("psiHpsi", None)


def dual_electron_V(Z, r: Pos):
    return -Z / r(1) - Z / r(2) + 1.0 / r(12)


def H(psi, V, DD):
    """Hamiltonian of a Helium-like atom"""
    h = -0.5 * DD + V * psi
    return h


def solid_R_L(L, vec):
    """calculate the solid harmonic functions"""
    x, y, z = vec[:, 0], vec[:, 1], vec[:, 2]
    r2 = x**2 + y**2 + z**2
    match L:
        case 0: return torch.ones_like(z)
        case 1: return z
        case 2: return 3.0 * z**2 - r2
        case 3: return z * (5.0 * z**2 - 3.0 * r2)
        case _: raise ValueError(f"Unsupported L={L}")


def deltas_to_alphas(delta1, delta2, limiter1=0.01, limiter2=0.001):
    """Ensure distinct positive decay rates (alpha2 > alpha1 > 0) to prevent psi == 0 collapse"""
    alpha1 = F.softplus(delta1) + limiter1
    alpha2 = alpha1 + F.softplus(delta2) + limiter2
    return alpha1, alpha2


def decay_ansatz(delta1, delta2, NN):
    """use exp(-alpha*r) factor to achieve bound conditions at infitity"""
    alpha1, alpha2 = deltas_to_alphas(delta1, delta2)
    def ansatz(r:Pos):
        output = NN(r.radii)
        u_NN = output[..., 0]
        g = output[..., 1]
        u = -alpha1 * r(1) - alpha2 * r(2) + u_NN
        return g*torch.exp(u)
    return ansatz


def symmetry_ansatz(ansatz, symmetry, L, r: Pos):
    """Considering symmetry/antisymmetry by swaping r1 and r2, to achieve ansatz psi(r1, r2) = pm psi(r2, r1) for Helium; R_L is introduced to 
    compute L!=0 states"""
    phi12 = solid_R_L(L, r[1]) * ansatz(r)
    phi21 = solid_R_L(L, r[2]) * ansatz(r.swap())
    psi =  phi12 + symmetry * phi21
    return psi

