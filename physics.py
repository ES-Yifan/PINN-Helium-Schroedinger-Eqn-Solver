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


def energy_V(Z, r1, r2, r12):
    return -Z / r1 - Z / r2 + 1.0 / r12


def H_psi(V, psi, grad2_psi = None, lap_psi = None):
    """Hamiltonian of a Helium-like atom"""
    Hpsi = -0.5 * lap_psi + V * psi
    return Hpsi


def psi_H_psi(V, psi, grad2_psi = None, lap_psi = None):
    T_exp_i = +0.5 * grad2_psi
    V_exp_i = V * psi ** 2.0
    H_exp_i = T_exp_i + V_exp_i
    return H_exp_i