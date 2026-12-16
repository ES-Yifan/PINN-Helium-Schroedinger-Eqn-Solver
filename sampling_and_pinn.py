import torch
import torch.nn as nn

import torch.distributions as D
from algebra_and_physics import Pos, DDpsi_and_psiDDpsi, decay_ansatz, symmetry_ansatz, energy_V
from loss_functions import Psi

torch.set_default_dtype(torch.float64)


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


class HeliumPINN(nn.Module):

    def __init__(self, cfg):
        super().__init__()    
        self.symmetry = cfg.symmetry
        self.Z = cfg.Z
        self.L = cfg.L

        # Bounded Tanh MLP learns nuclear cusps, screening, and singlet/triplet correlation
        self.net = nn.Sequential(
            nn.Linear(3, cfg.hidden_dim),
            nn.Tanh(),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
            nn.Tanh(),
            nn.Linear(cfg.hidden_dim, 2),
        )
        # output: [..., 0] -> exponential component u, [..., 1] -> coefficient g
        # basic ansatz g*exp(u + decay)

        self.delta1 = nn.Parameter(torch.tensor(cfg.init_delta1))  
        self.delta2 = nn.Parameter(torch.tensor(cfg.init_delta2))
        self.E = nn.Parameter(torch.tensor(cfg.init_E))        

    def forward(self, r: Pos):
        ansatz_u = decay_ansatz(self.delta1, self.delta2, self.net)
        psi = symmetry_ansatz(ansatz_u, self.symmetry, self.L, r)
        return psi

    def system(self, x, log_w = None, obtain_H = True):
        """Obtain rescaled (psi, Hpsi, psiHpsi, w) in series. will not rescale if log_w == None."""
        x = x.detach().requires_grad_(True)
        r = Pos(x)
        psi = self(r)

        if not obtain_H:
            return Psi(psi, 0.0, 0.0, 0.0, log_w)

        return Psi(psi, 
                   energy_V(self.Z, r), 
                   *DDpsi_and_psiDDpsi(psi, x, create_graph=(log_w is not None)),
                   log_w)