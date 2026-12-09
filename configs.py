import torch
from dataclasses import dataclass
from typing import Callable

import sampling_and_loss
from reference_values import *

@dataclass(frozen=True)
class Config:
    # Neuro Network
    device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hidden_dim: int = 64
    init_E : float = -2.4
    init_raw_alpha1: float = 0.0 
    init_raw_delta_alpha: float  = -0.2
        # Distinct positive decay rates (alpha2 > alpha1 > 0) prevent psi == 0 collapse
        # Initial alpha1 ~ 0.9; Initial alpha2 ~ 1.6
        # E Starts below the He+ ionization threshold (-2.0 Ha) in the bound-state sector

    # Training
    steps: int = 3500
    lr: float = 3e-3
    loss_function: Callable = sampling_and_loss.rms_loss
    ortho_loss_function: Callable = sampling_and_loss.ortho_loss
    ortho_punishment: float = 40.0
    
    # Sampling
    batch_size: int = 1024
    core_prob: float = 0.5
    radial_distribution: torch.distributions.Distribution | None = None

    # Physics
    state_cfg: tuple[str|float, ...] = ("H", "1", "s", "^1")
    ortho_psi: tuple[torch.nn.Module, ...] = tuple()

    # Monte Carlo Sampling
    n_walkers: int = 4000
    burn_in: int = 1000
    n_snaps: int = 6
    thin: int = 25
    mc_step_size: float = 0.9

    # Misc
    seed: int = 42

    def __post_init__(self):
        self.__dict__.update(convert_state_cfg(*self.state_cfg))

        #verify the validity of the state.
        if self.required_ortho < 0:
            raise ValueError(f"Invalid state: n={self.principle_n}, L={self.L}, symmetry={self.symmetry}")

        #initialise the distribution
        if self.radial_distribution is None:
            dist = sampling_and_loss.AdaptiveGamma(self.Z, self.principle_n, self.core_prob, device=self.device)
            object.__setattr__(self, "radial_distribution", dist)


def convert_state_cfg(Z: float|str, n: int|str, L: int|str, symm: int|str) -> dict:
    """Convert basic quantum values to dictionary, along with other derived quantites, so that it can be written into Config"""

    #convert short hand state names (if any) to quantum numbers
    def resolve(value, name_dict):
        if isinstance(value, str):
            rev_dict = {v: k for k, v in name_dict.items()}
            return rev_dict[value]
        return value
    Z = resolve(Z, NUCLEI)
    n = resolve(n, SHELLS)
    L = resolve(L, ORBITS)
    symm = resolve(symm, MULTIPLETS)

    #construct a LaTeX name for displaying
    match Z:
        case 1: charge_name = "^{-}"
        case 2: charge_name = ""
        case _: charge_name = f"^{{{Z-2}+}}"

    name = (fr"\text{{{NUCLEI[Z]}}}{charge_name}\,1s{SHELLS[n]}"
            fr"{ORBITS[L]}\,{MULTIPLETS[symm]}{ORBITS[L].upper()}").replace("1s1s","1s^2")\

    #determine degeneracy and the number of known required orthogonal states
    min_n = 2 if (L == 0 and symm == -1) else L + 1
    required_ortho = n - min_n

    try:
        dict_energy = EXACT_ENERGIES[NUCLEI[Z]][SHELLS[n]][ORBITS[L]][MULTIPLETS[symm]]
    except KeyError:
        dict_energy = None

    return dict(Z = Z, 
                principle_n = n, 
                L = L, 
                symmetry = symm,
                state_name = name, 
                exact_energy = dict_energy, 
                required_ortho = required_ortho)