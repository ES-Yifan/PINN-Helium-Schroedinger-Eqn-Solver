import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from datetime import datetime

from reference_values import obtain_exact_energy, NUCLEI, SHELLS, ORBITS, MULTIPLETS

def plot_results(electrons, radial_pairs, energy_hist, cfg, references:dict[str, float]):
    """Visualize 3D 1s2s cloud, (r1, r2) nodal line, and triplet energy convergence."""
    fig = plt.figure(plot_name(cfg), figsize=(15.5, 4.8))
    r_max = max(5.0, float(np.ceil(np.percentile(radial_pairs, 80))))

    # 1. 3D electron cloud
    pts = electrons[:9000]
    radii = np.linalg.norm(pts, axis=-1)
    ax1 = fig.add_subplot(131, projection="3d")
    sc = ax1.scatter(
        pts[:, 0], pts[:, 1], pts[:, 2],
        c=radii, cmap="plasma_r", s=1.6, alpha=0.32, vmin=0, vmax=6.0
    )
    ax1.set(xlim=(-r_max, r_max), ylim=(-r_max, r_max), zlim=(-r_max, r_max), xlabel=r"$x$ (Bohr)", ylabel=r"$y$ (Bohr)", zlabel=r"$z$ (Bohr)")
    ax1.set_title(fr"3D ${state_name(cfg)}$ Electron Cloud")
    fig.colorbar(sc, ax=ax1, shrink=0.6, label=r"Radius $r$ (Bohr)")

    # 2. Joint radial density P(r1, r2)
    ax2 = fig.add_subplot(132)
    counts, _, _, im = ax2.hist2d(radial_pairs[:, 0], radial_pairs[:, 1], bins=180, range=[[0, r_max], [0, r_max]], cmap="viridis")
    im.set_clim(0, np.percentile(counts[counts > 0], 96)) #adaptive


    ax2.plot([0, r_max], [0, r_max], color="cyan", ls="--", lw=1.2, alpha=0.8)
    ax2.set_aspect("equal")
    ax2.set(xlabel=r"$r_1$ (Bohr)", ylabel=r"$r_2$ (Bohr)", title=fr"${state_name(cfg)}$ Joint Radial Density $P(r_1, r_2)$")

    # 3. Ground-state energy convergence and reference energy values
    ax3 = fig.add_subplot(133)
    ax3.plot(energy_hist, lw=1.8, label=r"PINN Training")
    colors = plt.cm.tab10.colors
    for i, (name, val) in enumerate(references.items()):
        if val is not None:
            ax3.axhline(
                y=val,
                color=colors[i % len(colors)],
                linestyle='--',
                label=f'{name}: {val:.6f}'
            )

    ax3.set(xlabel="Training Step", ylabel="Energy (Hartree)", title="Eigenvalue Convergence")
    ax3.legend()
    ax3.grid(alpha=0.3)

    plt.tight_layout()

    if cfg.save_plot:
        out_dir = Path(cfg.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        plot_path = out_dir / f"{plot_name(cfg)}.png"
        fig.savefig(plot_path, dpi=300, bbox_inches="tight")
        print(f"Saved plot to: {plot_path}")

    if cfg.show_plot:
        plt.show()
    else:
        plt.close(fig)


def print_log(step, loss, E, cfg):
    E_exact = obtain_exact_energy(cfg)
    print(
    f"Step {step:4d} | Loss: {loss: 7f} | "
    f"E: {E:.6f} Ha | E_err: {((E-E_exact) if E_exact
                                            else float("nan")) : 6f}")


def state_name(cfg):
    """construct a LaTeX name for displaying."""
    match cfg.Z:
        case 1: charge_name = "^-"
        case 2: charge_name = ""
        case 3: charge_name = "^+"
        case _: charge_name = f"^{{{cfg.Z-2}+}}"

    name = (fr"\text{{{NUCLEI[cfg.Z]}}}{charge_name}\,1s{SHELLS[cfg.principle_n]}"
            fr"{ORBITS[cfg.L]}\,{MULTIPLETS[cfg.symmetry]}{ORBITS[cfg.L].upper()}").replace("1s1s","1s^2")

    return name

def plot_name(cfg, time = True, description=""):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S") if time else ""
    name = (f"{NUCLEI[cfg.Z]}_1s{SHELLS[cfg.principle_n]}{ORBITS[cfg.L]}"
            f"{MULTIPLETS[cfg.symmetry].replace("^","_")}{ORBITS[cfg.L].upper()}__{timestamp}{description}")

    return name