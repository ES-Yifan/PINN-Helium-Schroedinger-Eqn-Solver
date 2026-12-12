import torch
import torch.nn as nn

from algebra import non_zero_radii, softplus_alphas, grad2_and_lap, vec_pos
from physics import decay_ansatz, symmetry_ansatz, H_psi, psi_H_psi, energy_V
from sampling_and_loss import pinn_sample, rescale
from visualisation import print_log, state_name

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

    def system(self, x, log_w, obtain_H = True):
        """Obtain rescaled (psi, Hpsi, psiHpsi, w) in series. will not rescale if log_w == None."""
        x = x.detach().requires_grad_(True)
        psi = self(x)
        rescaling = (log_w is not None)

        if rescaling and not obtain_H:
            return rescale(psi, 0.0, 0.0, log_w)

        paras = (energy_V(self.Z, *non_zero_radii(x)),
                 psi,
                 *grad2_and_lap(psi, x, create_graph=rescaling))
        
        if not rescaling:
            return (psi, H_psi(*paras), None, None)
        
        return rescale(psi, H_psi(*paras), psi_H_psi(*paras), log_w)


def train_pinn(cfg):
    """Train with PDE residual, variational loss, and orthogonal residual (using the loss function specified in cfg)."""
    model = HeliumPINN(cfg).to(cfg.device)
    if len(cfg.ortho_psi) < cfg.required_ortho:
        raise ValueError(
            f"State {state_name(cfg)} requires at least {cfg.required_ortho} orthogonal "
            f"lower-lying state(s), but got {len(cfg.ortho_psi)}."
        )

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.steps)

    energy_hist = torch.empty(cfg.steps + 1, device=cfg.device)

    for step in range(cfg.steps+1):
        optimizer.zero_grad()

        sample = pinn_sample(cfg)
   
        psi_system = model.system(*sample)
        
        loss = cfg.loss_function(psi_system, model.E)

        if cfg.required_ortho:
            for prev_model in cfg.ortho_psi:
                with torch.no_grad():
                    psi0_system = prev_model.system(*sample, obtain_H=False)
                loss = loss + cfg.ortho_loss_function(psi0_system, psi_system)*cfg.ortho_punishment

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        energy_hist[step] = model.E.detach()
        if step % 100 == 0:
            print_log(step, loss.item(), model.E.item(), cfg)

    return model, energy_hist.cpu().tolist()