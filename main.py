import torch
import copy

from reference_values import exact_energy
from configs import Config, convert_state_cfg
from pinn import train_pinn
from visualisation import plot_results, state_name
from verification import sample_after_solution, monte_carlo_energy
import sampling_and_loss

torch.set_default_dtype(torch.float64)

def run_experiment(cfg : Config | None = None):
    """Basic framework of the training/verification/visualisation process"""
    cfg = cfg or Config()
    torch.manual_seed(cfg.seed)
    print(f"\nNow training for state {state_name(cfg)}, Exact_energy = {exact_energy(cfg)}." 
          f"\nLoss function: {cfg.loss_function.__name__}; ortho_punishment = {cfg.ortho_punishment}")
    model, energy_hist = train_pinn(cfg)
    with torch.no_grad():
        x_mc, electrons, radial_pairs = sample_after_solution(model,cfg)
    E_mc = monte_carlo_energy(model, x_mc)
    a1, a2 = model.alphas
    print(f"\nPINN E = {model.E.item():.6f} Ha | MC <E> = {E_mc:.6f} Ha | Exact value = {exact_energy(cfg)}")
    print(f"Learned decay scales: alpha1 = {a1.item():.3f}, alpha2 = {a2.item():.3f}")

    plot_results(electrons, radial_pairs, energy_hist, cfg, float(model.E), 
                 {"PINN Energy": model.E.item(),
                  "Exact Energy":exact_energy(cfg), 
                   r"$\langle E \rangle_{mc}$":E_mc})
    
    return copy.deepcopy(model.requires_grad_(False))

def quick_start(state_cfg: tuple[str|float|int, ...], **config_paras):
    """
    Args:
        `state_cfg`: (tuple) (*element name* (str) or *Z* (float), *shell number* (str or int), *orbit* (`"s"` `"p"` `"d"`...), *multiplet* (`"^1"` or `"^3"`))
        `steps`: (int) *the number of epochs in the training process* 
        `lost_function`: (Callable = `sampling_and_loss.hybrid_loss`) can also be `sampling_and_loss.rms_loss`, `.weighted_rms_loss`, `rayleigh_loss`, `dirichlet_loss`.
        `ortho_punishment`: (float = 0.4) *how effective the orthogonal loss is*
        `core_prob`: (float = 0.5) (0--1) *the extend to which the sampling focuses on the core area*
        `batchsize`: (int = 1024) *size of samples*
        `init_E` : (float = -2.4) *initial energy*
        `save_plot`: (bool)
        `show_plot`: (bool)
        `output_dir`: (str = "outputs")
        `ortho_puni_adaptivity` (bool=False)
        `...`

    Initialise Config() with exactly the same args and run the training.

    Automatically recursively run the experiment and find the necessary lower-lying 
    orthogonal states (if any), before training for the desired state."""

    ortho_hist = list(config_paras.pop("ortho_psi", ()))
    config = lambda cfg_list: Config(state_cfg=tuple(cfg_list),
                                     ortho_psi=tuple(ortho_hist),
                                     **config_paras)

    def recursion(current_cfg):
        cfg = config(current_cfg)

        if cfg.required_ortho > len(cfg.ortho_psi):
            prev_cfg = current_cfg.copy()
            prev_cfg[1] = cfg.principle_n - 1
            print(f"\nMust determine lower states before training {state_name(cfg)}")
            recursion(prev_cfg)

        cfg = config(current_cfg)

        model = run_experiment(cfg)
        ortho_hist.append(model)
        return model

    return recursion(list(state_cfg))

if __name__ == "__main__":


    #run_experiment(Config(state_cfg = ("He", "1", "s", "^1"), steps = 2000))
    #run_experiment(Config(state_cfg = ("He", "2", "p", "^1"), steps = 2000))
    #run_experiment(Config(state_cfg = ("He", "3", "d", "^3"), steps = 800, loss_function=sampling_and_loss.rayleigh_loss, core_prob= 0.5))
    #run_experiment(Config(state_cfg = ("He", "2", "s", "^1"), steps = 800, loss_function=sampling_and_loss.rayleigh_loss, core_prob= 0.5))
    """quick_start(state_cfg = ("He", "3", "s", "^1"), 
                steps = 1600, 
                loss_function=sampling_and_loss.hybrid_loss, 
                ortho_puni_adaptivity=True, core_prob=0.5, 
                save_plot=True, 
                show_plot=False)"""
    """quick_start(state_cfg = ("He", "5", "d", "^3"), 
                steps = 1600, 
                loss_function=sampling_and_loss.hybrid_loss, 
                ortho_puni_adaptivity=True, core_prob=0.5, 
                save_plot=True, 
                show_plot=False)"""
    """quick_start(state_cfg = ("He", "3", "s", "^3"), 
                steps = 1600, 
                loss_function=sampling_and_loss.hybrid_loss, 
                ortho_puni_adaptivity=True, 
                core_prob=0.5, 
                save_plot=True, 
                show_plot=False)"""
    quick_start(state_cfg = ("He", "4", "p", "^1"), 
                steps = 1600, 
                loss_function=sampling_and_loss.hybrid_loss, 
                ortho_puni_adaptivity=False, 
                core_prob=0.5, 
                save_plot=True, 
                show_plot=False)
