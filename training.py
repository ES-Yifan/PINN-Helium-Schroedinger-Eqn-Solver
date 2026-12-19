import torch

from sampling_and_pinn import HeliumPINN
from algebra_and_physics import Pos
from loss_functions import LossSystem
from visualisation import print_log, state_name
from reference_values import EPS

torch.set_default_dtype(torch.float64)


def pinn_sample(cfg, eps=EPS) -> Pos:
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

    return Pos(torch.cat(coords, dim=-1), log_w)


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

    
    if  cfg.required_ortho:
        loss_function = cfg.loss_function
        ortho_punishment = cfg.ortho_punishment
        ortho_psi = cfg.ortho_psi

        def total_loss(psi_system, E, sample_r):
            loss = loss_function(psi_system, E)
            for prev_model in ortho_psi:
                with torch.no_grad():
                    psi0_system = LossSystem(prev_model, prev_model.V, sample_r)
                loss = loss + (psi0_system * psi_system) * ortho_punishment
            return loss
        
    else:
        total_loss = lambda psi_system, E, sample_r: cfg.loss_function(psi_system, E)

    #try: total_loss = torch.compile(total_loss); except: print("compiling not available")
    
    for step in range(cfg.steps+1):
        optimizer.zero_grad()

        sample_r = pinn_sample(cfg)

        psi_system = LossSystem(model, model.V, sample_r)
        
        loss = total_loss(psi_system, model.E, sample_r)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        energy_hist[step] = model.E.detach()
        if step % 100 == 0:
            print_log(step, loss.item(), model.E.item(), cfg)

    return model, energy_hist.cpu().tolist()