import torch
import torch.nn as nn

from reference_values import *
from algebra import non_zero_radii, softplus_alphas, laplacian, vec_pos
from physics import decay_ansatz, symmetry_ansatz, H_psi
from sampling_and_loss import pinn_sample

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

        self.raw_alpha1 = nn.Parameter(torch.tensor(cfg.init_raw_alpha1))  
        self.raw_delta_alpha = nn.Parameter(torch.tensor(cfg.init_raw_delta_alpha))
        self.E = nn.Parameter(torch.tensor(cfg.init_E))        
    
    @property
    def alphas(self):
        return softplus_alphas(self.raw_alpha1, self.raw_delta_alpha)

    def forward(self, x):
        ansatz_u = decay_ansatz(self.alphas, self.net)
        psi = symmetry_ansatz(ansatz_u, self.symmetry, self.L, *vec_pos(x), *non_zero_radii(x))
        return psi

    def psi_and_Hpsi(self, x):
        x = x.detach().requires_grad_(True)
        psi = self(x)
        return psi, H_psi(self.Z, psi, laplacian(psi,x), *non_zero_radii(x))


def train_pinn(cfg):
    """Train with RMS-normalized Huber PDE residual to handle the nodal surface safely."""
    model = HeliumPINN(cfg).to(cfg.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.steps)
    energy_hist = []

    for step in range(cfg.steps+1):
        optimizer.zero_grad()

        x, weights = pinn_sample(cfg)
   
        psi, Hpsi = model.psi_and_Hpsi(x)
        
        loss = cfg.loss_function(psi, Hpsi, model.E, weights)

        if cfg.ortho_psi:
            for prev_model in cfg.ortho_psi:
                with torch.no_grad():
                    psi0 = prev_model(x)
                loss = loss + cfg.ortho_loss_function(psi0, psi, weights)*cfg.ortho_punishment

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        energy_hist.append(model.E.item())
        if step % 100 == 0:
            print(
                f"Step {step:4d} | Residual: {loss.item():.6f} | "
                f"E: {model.E.item():.6f} Ha | E - E_exact: {model.E.item()-cfg.exact_energy:.6f}"
            )

    return model, energy_hist



