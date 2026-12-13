from pathlib import Path
import inspect

EPS = 1e-13 #introduce eps to prevent zero-division



NUCLEI = {1: "H",
          2: "He",
          3: "Li",
          4: "Be"}

SHELLS = {n : f"{n}" for n in range(1,10)}

ORBITS = {0: "s", 
          1: "p",
          2: "d",
          3: "f"}

MULTIPLETS = { 1: "^1",
              -1: "^3"}


#ENSURE THE PINN IS BLIND TO EXACR ENERGY VALUES
def exact_energy(cfg):
    frame = inspect.currentframe()
    caller = frame.f_back
    caller_name = Path(caller.f_code.co_filename).name
    if caller_name != "visualisation.py": 
        raise RuntimeError(f"Exact energy values have been leaked into {caller_name}")
    del frame
    
    __EXACT_ENERGIES = {
        "H": {
            "1": {
                "s": {
                    "^1": (-0.527751),
                },
            },
        },
        "He": {
            "1": {
                "s": {
                    "^1": (-2.903724),
                },
            },
            "2": {
                "s": {
                    "^1": (-2.145974),
                    "^3": (-2.175229),
                },
                "p": {
                    "^1": (-2.123843),
                    "^3": (-2.133164),
                },
            },
            "3": {
                "s": {
                    "^1": (-2.061272),
                    "^3": (-2.068689),
                },
                "p": {
                    "^1": (-2.055146),
                    "^3": (-2.058081),
                },
                "d": {
                    "^1": (-2.055621),
                    "^3": (-2.055636),
                },
            },
            "4": {
                "s": {
                    "^1": (-2.033587),
                    "^3": (-2.036512),
                },
                "p": {
                    "^1": (-2.031070),
                    "^3": (-2.032324),
                },
                "d": {
                    "^1": (-2.031280),
                    "^3": (-2.031289),
                },
                "f": {
                    "^1": (-2.031255),
                    "^3": (-2.031255),  
                },
            },
        },
        "Li": {
            "1": {
                "s": {
                    "^1": (-7.279913),
                },
            },
            "2": {
                "s": {
                    "^1": (-5.04087),
                    "^3": (-5.110727),
                },
                "p": {
                    "^1": (-4.993351),
                    "^3": (-5.027716),
                },
            },
        },
        "Be": {
            "1": {
                "s": {
                    "^1": (-13.655566),
                },
            },
            "2": {
                "s": {
                    "^1": (-9.18487),
                    "^3": (-9.297166),
                },
                "p": {
                    "^1": (-9.110772),
                    "^3": (-9.174973),
                },
            },
        },
    }

    try:
        return __EXACT_ENERGIES[NUCLEI[cfg.Z]][SHELLS[cfg.principle_n]][ORBITS[cfg.L]][MULTIPLETS[cfg.symmetry]]
    except KeyError:
        return None


