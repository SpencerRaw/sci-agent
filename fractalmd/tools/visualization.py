"""Visualization tools for MD simulation results."""

import os
from pathlib import Path
from typing import Any


def plot_free_energy_landscape(
    x_centers: list[float],
    y_centers: list[float],
    fes: list[list[float]],
    output_path: str = "fes.png",
    xlabel: str = "CV1 (rad)",
    ylabel: str = "CV2 (rad)",
    title: str = "Free Energy Surface",
) -> dict[str, Any]:
    """Plot a 2D free energy surface.

    Args:
        x_centers: Bin centers along CV1.
        y_centers: Bin centers along CV2.
        fes: 2D array of free energy values (kJ/mol), shape [len(y), len(x)].
        output_path: Path for the output PNG.
        xlabel, ylabel, title: Plot labels.

    Returns:
        Dict with output info.
    """
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 6))
    fes_arr = np.array(fes)
    fes_arr = np.clip(fes_arr, 0, fes_arr.max())

    im = ax.contourf(
        x_centers, y_centers, fes_arr,
        levels=20, cmap="viridis",
    )
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("Free Energy (kJ/mol)")

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {
        "output_path": output_path,
        "figsize": [8, 6],
        "fes_min_kjmol": float(fes_arr.min()),
        "fes_max_kjmol": float(fes_arr.max()),
    }


def plot_rmsd(
    rmsd_values: list[float],
    output_path: str = "rmsd.png",
    title: str = "RMSD vs Reference",
) -> dict[str, Any]:
    """Plot RMSD over the trajectory."""
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(rmsd_values, linewidth=0.5)
    ax.set_xlabel("Frame")
    ax.set_ylabel("RMSD (nm)")
    ax.set_title(title)
    ax.axhline(y=np.mean(rmsd_values), color="r", linestyle="--", alpha=0.5)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {"output_path": output_path, "mean_rmsd_nm": float(np.mean(rmsd_values))}


def plot_ramachandran(
    phi_values: list[float],
    psi_values: list[float],
    output_path: str = "ramachandran.png",
) -> dict[str, Any]:
    """Plot a Ramachandran map (phi vs psi density)."""
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    phi = np.array(phi_values)
    psi = np.array(psi_values)
    valid = ~(np.isnan(phi) | np.isnan(psi))
    phi = phi[valid]
    psi = psi[valid]

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.hist2d(
        phi, psi, bins=60,
        range=[[-np.pi, np.pi], [-np.pi, np.pi]],
        cmap="inferno",
    )
    ax.set_xlabel(r"$\phi$ (rad)")
    ax.set_ylabel(r"$\psi$ (rad)")
    ax.set_title("Ramachandran Map")
    ax.set_xlim(-np.pi, np.pi)
    ax.set_ylim(-np.pi, np.pi)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {"output_path": output_path, "n_points": len(phi)}
