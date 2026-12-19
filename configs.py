import torch
from dataclasses import dataclass
from collections.abc import Callable

from algebra_and_physics import dual_electron_V, Pos
from loss_functions import LossSystem
from sampling_and_pinn import AdaptiveGamma
from reference_values import NUCLEI, SHELLS, ORBITS, MULTIPLETS

torch.set_default_dtype(torch.float64)


@dataclass(frozen=True)
class Config:
    # Neuro Network
    device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hidden_dim: int = 64
    init_E : float = -2.4
    init_E_adaptivity: bool = False
    init_delta1: float = 0.0 
    init_delta2: float  = -0.2 
    # Distinct positive decay rates (alpha2 > alpha1 > 0) prevent psi == 0 collapse
    # softplus(delta1) = alpha1 - 0
    # softplus(delta2) = alpha2 - alpha1 (see algebra_and_physics.deltas_to_alphas)
    # Initial alpha1 ~ 0.7; Initial alpha2 ~ 1.3


    # Training
    steps: int = 3500
    lr: float = 3e-3
    loss_function: Callable[[LossSystem, torch.nn.Parameter,], torch.Tensor] = LossSystem.hybrid_loss
    ortho_punishment: float = 0.4
    ortho_puni_adaptivity: bool = False
    ortho_puni_adaptor: Callable[["Config"], float] = lambda cfg: 125/(52*cfg.principle_n-45*cfg.required_ortho-37)
    
    # Sampling
    batch_size: int = 1024
    core_prob: float = 0.5
    radial_distribution: torch.distributions.Distribution | None = None

    # Physics
    state_cfg: tuple[str|float, ...] = ("H", "1", "s", "^1")
    potential: Callable[[float, Pos], torch.Tensor] = dual_electron_V
    ortho_psi: tuple[torch.nn.Module, ...] = tuple()

    # Monte Carlo Sampling
    mc_walkers: int = 4000
    mc_burn_in_steps: int = 1000
    mc_snaps: int = 6
    mc_thin: int = 25
    mc_step_size: float = 0.9
    mc_target_acc: float = 0.4
    mc_adaptive_rate: float = 0.05 
    mc_step_size_boundaries: tuple = (1e-4, 10.0)

    # Misc
    seed: int = 42
    #save_model: bool = False
    save_plot: bool = False
    show_plot: bool = True
    output_dir: str = "outputs"
    

    def __post_init__(self):
        self.__dict__.update(convert_state_cfg(*self.state_cfg))

        #verify the validity of the state.
        if self.required_ortho < 0:
            raise ValueError(f"Invalid state: n={self.principle_n}, L={self.L}, symmetry={self.symmetry}")

        #initialise the distribution
        object.__setattr__(self, "radial_distribution",
                            (self.radial_distribution 
                             or AdaptiveGamma(
                                 self.Z, self.principle_n, self.core_prob, device=self.device)))

        #adaptive loss punishment
        ortho_adjust = (self.required_ortho
                        and (self.ortho_puni_adaptor(self)*self.ortho_puni_adaptivity
                             or 1))
                                                       
        object.__setattr__(self,"ortho_punishment", round(ortho_adjust*self.ortho_punishment,2))

        #adaptive initial energy
        if self.init_E_adaptivity:
            E_ionisation = -0.5 * self.Z**2
            E_lower_bound = max([model.E.item() for model in self.ortho_psi]+[-(self.Z-0.3)**2])
            object.__setattr__(self, "init_E", round(0.40*E_ionisation+0.60*E_lower_bound,2))

        


def convert_state_cfg(Z: float|str, n: int|str, L: int|str, symm: int|str) -> dict:
    """Convert basic quantum values to dictionary, along with other derived quantites, so that it can be written into Config"""

    #convert short hand state names (if any) to quantum numbers
    resolve = lambda val, d: next((k for k, v in d.items() if v==val),val) 

    Z = resolve(Z, NUCLEI)
    n = resolve(n, SHELLS)
    L = resolve(L, ORBITS)
    symm = resolve(symm, MULTIPLETS)

    #determine degeneracy and the number of known required orthogonal states
    min_n = 2 if (L == 0 and symm == -1) else L + 1
    required_ortho = n - min_n

    return dict(Z = Z, 
                principle_n = n, 
                L = L, 
                symmetry = symm,
                required_ortho = required_ortho)