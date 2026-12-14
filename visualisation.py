import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

from reference_values import exact_energy, NUCLEI, SHELLS, ORBITS, MULTIPLETS

def plot_results(electrons, radial_pairs, E_mc, energy_hist, cfg, trained_E, other_references:dict[str, float],percentile=92):
    """Visualise the result, including 3D elctron cloud, joint prob, and covergence curve."""

    print(f"\nPINN E = {trained_E:.6f} Ha | MC <E> = {E_mc:.6f} Ha | Exact value = {exact_energy(cfg)}")

    references = {"PINN Energy": trained_E, "Exact Energy": exact_energy(cfg)} | other_references

    r_max = max(5, int(np.ceil(np.percentile(radial_pairs, percentile))))

    #_____________________________________________________________
    # 0. Layout

    layout = [
        ['left',  'top_right'   ],
        ['left', 'bottom_right'],
        ['left',  'description']]
    plt.rc('font', size=8)
    fig, axs = plt.subplot_mosaic(
        layout,
        num=plot_name(cfg, trained_E),
        figsize=(12, 8.2),
        gridspec_kw={
            "width_ratios": [1.35, 0.8],
            "height_ratios": [1.30, 1.0, 0.08],
            "hspace": 0.35,
            "wspace": 0.15,
        },
        per_subplot_kw={"left": {"projection": "3d"}},
    )

    fig.subplots_adjust(left=0.03, right=0.96, top=0.93, bottom=0.05)

    #_____________________________________________________________
    # 1. 3D electron cloud

    pts = electrons[:9000]
    radii = np.linalg.norm(pts, axis=-1)

    ax1 = axs["left"]
    sc = ax1.scatter(
        pts[:, 0], pts[:, 1], pts[:, 2],
        c=radii, cmap="plasma_r", s=1.8, alpha=0.38, vmin=0, vmax=r_max - 2
    )
    ax1.set(
        xlim=(-r_max, r_max), ylim=(-r_max, r_max), zlim=(-r_max, r_max),
        xlabel=r"$x$/Bohr", ylabel=r"$y$/Bohr", zlabel=r"$z$/Bohr"
    )
    ax1.set_box_aspect((1, 1, 1))
    ax1.set_title(
        fr"$\overline{{\text{{3D }} \text{{ Electron Cloud        }}}}$",
          fontsize=11.3, loc="left", pad=8, y=0.97
    )

    ax1.view_init(elev=26, azim=13)

    #colourbar
    cax = ax1.inset_axes([0.5, -0.04, 0.35, 0.01])
    fig.colorbar(
        sc, ax=ax1, cax=cax, 
        orientation='horizontal', aspect = 120, extend='max',
        boundaries=np.linspace(0, r_max, 256), 
        ticks=range(0, r_max, int(r_max/4)))

    ax1.text2D(0.47, -0.04 + 0.01 / 2, 
               "Radius/Bohr", transform=ax1.transAxes,
                ha='right', va='center', 
                fontsize=11)

    #_____________________________________________________________
    # 2. Joint radial density P(r1, r2)

    ax2 = axs["top_right"]
    counts, _, _, im = ax2.hist2d(
        radial_pairs[:, 0], radial_pairs[:, 1],
        bins=180, range=[[0, r_max], [0, r_max]], cmap="viridis"
    )
    if np.any(counts > 0):
        im.set_clim(0, np.percentile(counts[counts > 0], percentile))

    #diagonal line
    ax2.plot([0, r_max], [0, r_max], color="cyan", ls="--", lw=1.2, alpha=0.8)

    ax2.set_aspect("equal")

    ax2.set_xlabel(r"$r_1$/Bohr", loc='right',  labelpad=0)
    ax2.set_ylabel(r"$r_2$/Bohr", loc='bottom', labelpad=0)

    #colourbar
    cbar2=fig.colorbar(
        im, ax=ax2, 
        orientation='vertical', shrink=0.6, aspect=30, anchor=(0.3,0),
        extend='max',ticks=[]
    )
    cbar2.ax.set_xlabel("$P$")

    ax2.set_title(
        fr"$\overline{{\text{{ Joint Radial Density }} P(r_1, r_2)\text{{        }}}}$",
        loc="left", fontsize=10, pad=6
    )

    #_____________________________________________________________
    # 3. Energy convergence and reference energy values

    ax3 = axs['bottom_right']
    ax3.plot(energy_hist, lw=1.8, label=r"PINN Training")

    # Cycling colours
    colors = plt.cm.tab10.colors
    for i, (name, val) in enumerate(references.items()):
        if val is not None:
            ax3.axhline(
                y=val, color=colors[i % len(colors)],
                linestyle='--', lw=0.9,
                label=f'{name}: {val:.6f}'
            )

    ax3.set_xlabel(r"Training Step", loc='right',  labelpad=0)
    ax3.set_ylabel(r"$E$/Hartree", loc='bottom', labelpad=0)

    ax3.legend(fontsize=7.5, framealpha=0.85)

    ax3.grid(alpha=0.3)

    ax3.set_title(r"$\overline{\text{Eigenvalue Convergence        }}$", loc="left", fontsize=10, pad=6)

    #_____________________________________________________________
    # 4. Descriptions

    description = axs["description"]
    description.axis('off')

    exact_E = exact_energy(cfg)
    exact_E_str = f'{exact_E:.6f}' if exact_E else "N/A"
    err_str = ("N/A" if exact_E is None
               else f"{abs(trained_E - exact_E):.6f}" 
                    f" ({abs(trained_E - exact_E) / abs(exact_E) * 100:.4f}%)")
    ortho_str = cfg.ortho_punishment or "N/A"

    text = (fr"${{{state_name(cfg)}}}$. {cfg.steps} steps, {cfg.loss_function.__name__}, ortho_punishment={ortho_str},""\n"
            f"sampled by {cfg.radial_distribution.name}(batch_size={cfg.batch_size}, core_prob={cfg.core_prob})""\n"
            fr"Energy: init={cfg.init_E:.2f}, trained={trained_E:.6f}, exact={exact_E_str}, error={err_str}""\n\n"
            "(c) Emushi Sakuraba (2026)")

    description.text(
        1.0, 0.5, text, transform=description.transAxes, 
        ha="right", va="center", fontsize=6, linespacing=1.4,
        color="#333333"
    )

    #_____________________________________________________________
    # 5. Title

    fig.text(0.3, 0.984, 
             fr"${state_name(cfg)}$""\n\n",
            fontsize=13, fontweight="ultralight", ha='left', va="top", color="#444444")
    fig.text(0.3, 0.9545, 
             rf"$_{{{{\text{{Trained }} E={trained_E:.6f}\, \mathrm{{Ha}}}}}}$",
            fontsize=13, fontweight="ultralight", ha='left', va="top", color="#444444")
    fig.text(0.03, 0.99, 
             fr"$\left(\frac{{1}}{{r_{{12}}}} - \frac{{{int(cfg.Z)}}}{{r_{{1}}}} - \frac{{{int(cfg.Z)}}}{{r_{{2}}}}\right)\,\psi-\frac{{1}}{{2}}\left(\text{{∇}}_1^2+\text{{∇}}_2^2\right)\,\psi=E\psi$"
             +(" "*1)+"\n"
             r"$_\text{Physics-Informed Neural Network}$",
            fontsize=13, fontweight="ultralight", va="top",bbox=dict(boxstyle="square,pad=0.6",fc="#D39FB7D2", linewidth=0, alpha=0.2), ha='left',color="#444444")
    #=============================================================
    # Save and Show

    if cfg.save_plot:
        out_dir = Path(cfg.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        plot_path = out_dir / f"{plot_name(cfg, trained_E)}.png"
        fig.savefig(plot_path, dpi=250, bbox_inches="tight")
        print(f"Saved plot to: {plot_path}")

    if cfg.show_plot:
        plt.show()
    else:
        plt.close(fig)


################################################################

# PINN log output

def print_log(step, loss, E, cfg):
    E_exact = exact_energy(cfg)
    print(
    f"Step {step:4d} | Loss: {loss: 7f} | "
    f"E: {E:.6f} Ha | E_err: {((E-E_exact) if E_exact
                                            else float("nan")) : 6f}")

def print_intro(cfg):
    print(f"\nNow training for state {state_name(cfg)}, Exact_energy = {exact_energy(cfg)}." 
        f"\nLoss function: {cfg.loss_function.__name__}; init_E = {cfg.init_E}, ortho_punishment = {cfg.ortho_punishment}")

################################################################


# Generate Names

def state_name(cfg):
    """construct a LaTeX name for displaying."""
    match cfg.Z:
        case 1: charge_name = "^-"
        case 2: charge_name = ""
        case 3: charge_name = "^+"
        case _: charge_name = f"^{{{cfg.Z-2}+}}"

    name = (fr"\mathrm{{{NUCLEI[cfg.Z]}{charge_name}\,1s{SHELLS[cfg.principle_n]}{ORBITS[cfg.L]}}}"
            fr"\,{MULTIPLETS[cfg.symmetry]}{ORBITS[cfg.L].upper()}").replace("1s1s","1s^2")

    return name

def plot_name(cfg, E, description=""):
    name = (f"{NUCLEI[cfg.Z]}_1s{SHELLS[cfg.principle_n]}{ORBITS[cfg.L]}"
            f"{MULTIPLETS[cfg.symmetry].replace("^","_")}{ORBITS[cfg.L].upper()}__{float(E):.6f}{description}")

    return name