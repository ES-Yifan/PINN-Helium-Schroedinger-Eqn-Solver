import torch

from algebra import solid_R_L
from reference_values import *


def decay_ansatz(alphas, NN):
    """use exp(-alpha*r) factor to achieve bound conditions at infitity"""
    def ansatz(ra, rb, rab):
        network_input = torch.stack([ra, rb, rab], dim=-1)
        output = NN(network_input)
        u_NN = output[..., 0]
        g = output[..., 1]
        u = -alphas[0] * ra - alphas[1] * rb + u_NN
        return g*torch.exp(u)
    return ansatz


def symmetry_ansatz(ansatz, symmetry, L, pos1, pos2, r1, r2, r12):
    """Considering symmetry/antisymmetry by swaping r1 and r2, to achieve ansatz psi(r1, r2) = pm psi(r2, r1) for Helium; R_L is introduced to 
    compute L!=0 states"""
    phi12 = ansatz(r1, r2, r12)
    phi21 = ansatz(r2, r1, r12)

    psi = solid_R_L(L, pos1) * phi12 + symmetry * solid_R_L(L, pos2) * phi21
    return psi


def H_psi(Z, psi, lap_psi, r1, r2, r12):
    """Hamiltonian of a Helium-like atom"""
    V = -Z / r1 - Z / r2 + 1.0 / r12

    Hpsi = -0.5 * lap_psi + V * psi

    return Hpsi
