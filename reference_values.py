EPS = 1e-10 #introduce eps to prevent zero-division



NUCLEI = {"H": dict(Z=1),
          "He": dict(Z=2),
          "Li": dict(Z=3),
          "Be": dict(Z=4)}

SHELLS = {f"{n}": dict(principle_n=n) for n in range(1,5)}

ORBITS = {"s": dict(L=0), 
          "p": dict(L=1),
          "d": dict(L=2),
          "f": dict(L=3)}

MULTIPLETS = {"^1": dict(symmetry=1),
              "^3": dict(symmetry=-1)}

EXACT_ENERGIES = {
    "H": {
        "1": {
            "s": {
                "^1": dict(exact_energy=-0.527751),
            },
        },
    },
    "He": {
        "1": {
            "s": {
                "^1": dict(exact_energy=-2.903724),
            },
        },
        "2": {
            "s": {
                "^1": dict(exact_energy=-2.145974),
                "^3": dict(exact_energy=-2.175229),
            },
            "p": {
                "^1": dict(exact_energy=-2.123843),
                "^3": dict(exact_energy=-2.133164),
            },
        },
        "3": {
            "s": {
                "^1": dict(exact_energy=-2.061272),
                "^3": dict(exact_energy=-2.068689),
            },
            "p": {
                "^1": dict(exact_energy=-2.055146),
                "^3": dict(exact_energy=-2.058081),
            },
            "d": {
                "^1": dict(exact_energy=-2.055621),
                "^3": dict(exact_energy=-2.055636),
            },
        },
        "4": {
            "s": {
                "^1": dict(exact_energy=-2.033587),
                "^3": dict(exact_energy=-2.036512),
            },
            "p": {
                "^1": dict(exact_energy=-2.031070),
                "^3": dict(exact_energy=-2.032324),
            },
            "d": {
                "^1": dict(exact_energy=-2.031280),
                "^3": dict(exact_energy=-2.031289),
            },
            "f": {
                "^1": dict(exact_energy=-2.031255),
                "^3": dict(exact_energy=-2.031255),  
            },
        },
    },
    "Li": {
        "1": {
            "s": {
                "^1": dict(exact_energy=-7.279913),
            },
        },
        "2": {
            "s": {
                "^1": dict(exact_energy=-5.04087),
                "^3": dict(exact_energy=-5.110727),
            },
            "p": {
                "^1": dict(exact_energy=-4.993351),
                "^3": dict(exact_energy=-5.027716),
            },
        },
    },
    "Be": {
        "1": {
            "s": {
                "^1": dict(exact_energy=-13.655566),
            },
        },
        "2": {
            "s": {
                "^1": dict(exact_energy=-9.18487),
                "^3": dict(exact_energy=-9.297166),
            },
            "p": {
                "^1": dict(exact_energy=-9.110772),
                "^3": dict(exact_energy=-9.174973),
            },
        },
    },
}