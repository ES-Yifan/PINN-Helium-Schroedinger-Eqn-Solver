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
    Z: float = 2.0
    L: int = 0
    principle_n: int = 1
    state_name: str | None = None
    ortho_series: tuple[str, ...] | None = None
    symmetry: int = 1 #+1: singlet; -1: triplet
    exact_energy: float | None = None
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
        min_n = 2 if (self.L == 0 and self.symmetry == -1) else self.L + 1

        #verify the validity of the state and if enough ortho_psi are given.
        if self.principle_n < min_n:
            raise ValueError(
                f"Invalid state: n={self.principle_n}, L={self.L}, symmetry={self.symmetry} "
                f"(minimum allowed n is {min_n})"
            )

        required_ortho = self.principle_n - min_n
        if len(self.ortho_psi) < required_ortho:
            raise ValueError(
                f"State {self.state_name} requires at least {required_ortho} orthogonal "
                f"lower-lying state(s), but got {len(self.ortho_psi)}."
            )

        #initialise the distribution
        if self.radial_distribution is None:
            dist = sampling_and_loss.AdaptiveGamma(self.Z, self.principle_n, self.core_prob, device=self.device)
            object.__setattr__(self, "radial_distribution", dist)

def state_cfg(nucleus:str, shell:str, orbit:str, multiplet:str) -> dict:
    name = fr"\text{{{nucleus}}}\,1s{shell}{orbit}\,{multiplet}{orbit.upper()}".replace("1s1s","1s^2")

    try:
        dict_energy = EXACT_ENERGIES[nucleus][shell][orbit][multiplet]
    except KeyError:
        dict_energy = dict()

    return (
        NUCLEI[nucleus]
        | MULTIPLETS[multiplet]
        | SHELLS[shell]
        | ORBITS[orbit]
        | dict_energy
        | dict(state_name=name, ortho_series = (nucleus, orbit, multiplet))
         )

