import torch
import torch.nn.functional as F

from reference_values import *


def non_zero_radii(x, eps=EPS):
    """Avoid zero-division by r"""
    r1 = torch.sqrt((x[:, :3] ** 2).sum(dim=-1) + eps)
    r2 = torch.sqrt((x[:, 3:] ** 2).sum(dim=-1) + eps)
    r12 = torch.sqrt(((x[:, :3] - x[:, 3:]) ** 2).sum(dim=-1) + eps)

    return r1, r2, r12


def vec_pos(x):
    pos1 = x[:, :3]
    pos2 = x[:, 3:]
    return pos1, pos2


def softplus_alphas(raw_alpha1, raw_delta):
    """Ensure distinct positive decay rates (alpha2 > alpha1 > 0) prevent psi == 0 collapse"""
    alpha1 = F.softplus(raw_alpha1) + 0.1
    alpha2 = alpha1 + F.softplus(raw_delta) + 0.05
    return alpha1, alpha2


def laplacian(psi,x):
    grad_psi = torch.autograd.grad(psi.sum(), x, create_graph=True)[0]
    lap_psi = torch.zeros_like(psi)
    for k in range(6):
        lap_psi = lap_psi + torch.autograd.grad(
            grad_psi[:, k].sum(), x, create_graph=True
        )[0][:, k]
    return lap_psi


def solid_R_L(L, pos):
    """calculate the solid harmonic functions"""
    x, y, z = pos[:, 0], pos[:, 1], pos[:, 2]
    r2 = x**2 + y**2 + z**2
    match L:
        case 0: return torch.ones_like(z)
        case 1: return z
        case 2: return 3.0 * z**2 - r2
        case 3: return z * (5.0 * z**2 - 3.0 * r2)
        case _: raise ValueError(f"Unsupported L={L}")