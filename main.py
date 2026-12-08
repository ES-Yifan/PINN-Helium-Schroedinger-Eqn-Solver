import torch
import copy

from reference_values import *
from configs import Config, state_cfg
from pinn import train_pinn
from visualisation import plot_results
from verification import sample_after_solution, monte_carlo_energy
import sampling_and_loss

def run_experiment(ortho_hist:dict, cfg=Config()):
    torch.manual_seed(cfg.seed)
    print(f"\nNow training for state {cfg.state_name}, Exact_energy = {cfg.exact_energy}")
    model, energy_hist = train_pinn(cfg)
    with torch.no_grad():
        x_mc, electrons, radial_pairs = sample_after_solution(model,cfg)
    E_mc = monte_carlo_energy(model, x_mc)
    a1, a2 = model.alphas
    print(f"\nPINN E = {model.E.item():.6f} Ha | MC <E> = {E_mc:.6f} Ha | Exact value = {cfg.exact_energy}")
    print(f"Learned decay scales: alpha1 = {a1.item():.3f}, alpha2 = {a2.item():.3f}")

    plot_results(electrons, radial_pairs, energy_hist, cfg, {"PINN Energy": model.E.item(),
                                                             "Exact Energy":cfg.exact_energy, 
                                                             r"$\langle E \rangle_{mc}$":E_mc})

    if cfg.ortho_series not in ortho_hist.keys():
        ortho_hist[cfg.ortho_series] = tuple()
    ortho_hist[cfg.ortho_series] += (copy.deepcopy(model.requires_grad_(False)),)

if __name__ == "__main__":

    ortho_hist = {}

    #run_experiment(ortho_hist, Config(**state_cfg("He", "1", "s", "^1"), steps = 2000))
    #run_experiment(ortho_hist, Config(**state_cfg("He", "2", "s", "^1"), ortho_psi = ortho_hist[("He", "s", "^1")], steps = 2000))
    #run_experiment(ortho_hist, Config(**state_cfg("He", "2", "p", "^1"), steps = 2000))
    run_experiment(ortho_hist, Config(**state_cfg("He", "4", "f", "^3"), steps = 2000))