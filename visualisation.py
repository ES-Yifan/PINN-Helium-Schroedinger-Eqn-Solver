import matplotlib.pyplot as plt
import numpy as np


def plot_results(electrons, radial_pairs, energy_hist, cfg, references:dict[str, float]):
    """Visualize 3D 1s2s cloud, (r1, r2) nodal line, and triplet energy convergence."""
    fig = plt.figure(figsize=(15.5, 4.8))

    # 1. 3D electron cloud showing dense 1s core + diffuse 2s outer halo
    pts = electrons[:9000]
    radii = np.linalg.norm(pts, axis=-1)
    ax1 = fig.add_subplot(131, projection="3d")
    sc = ax1.scatter(
        pts[:, 0], pts[:, 1], pts[:, 2],
        c=radii, cmap="plasma_r", s=2, alpha=0.35, vmin=0, vmax=6.0
    )
    ax1.scatter([0], [0], [0], color="white", edgecolor="black", s=40, label="Nucleus")
    ax1.set(xlim=(-6, 6), ylim=(-6, 6), zlim=(-6, 6), xlabel=r"$x$ (Bohr)", ylabel=r"$y$ (Bohr)", zlabel=r"$z$ (Bohr)")
    ax1.set_title(fr"3D ${cfg.state_name}$ Electron Cloud")
    fig.colorbar(sc, ax=ax1, shrink=0.6, label=r"Radius $r$ (Bohr)")

    # 2. Joint radial density P(r1, r2) highlighting node r1 = r2
    ax2 = fig.add_subplot(132)
    ax2.hist2d(radial_pairs[:, 0], radial_pairs[:, 1], bins=90, range=[[0, 8], [0, 8]], cmap="inferno")
    ax2.plot([0, 8], [0, 8], color="cyan", ls="--", lw=1.2, alpha=0.8, label=r"$r_1 = r_2$")
    ax2.set_aspect("equal")
    ax2.set(xlabel=r"$r_1$ (Bohr)", ylabel=r"$r_2$ (Bohr)", title=fr"${cfg.state_name}$ Joint Radial Density $P(r_1, r_2)$")
    ax2.legend()

    # 3. Ground-state energy convergence and reference energy values
    ax3 = fig.add_subplot(133)
    ax3.plot(energy_hist, lw=1.8, label=r"PINN Training")
    colors = plt.cm.tab10.colors

    for i, (name, val) in enumerate(references.items()):
        if val != None:
            plt.axhline(
                y=val,
                color=colors[i % len(colors)],
                linestyle='--',
                label=f'{name}: {val:.6f}'
            )

    ax3.set(xlabel="Training Step", ylabel="Energy (Hartree)", title="Eigenvalue Convergence")
    ax3.legend()
    ax3.grid(alpha=0.3)

    plt.tight_layout()
    plt.show()
