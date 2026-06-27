"""MD analysis tool wrappers — MDAnalysis and MDTraj for trajectory analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import json


def analyze_trajectory(
    topology_path: str,
    trajectory_path: str,
    analyses: list[str] | None = None,
) -> dict[str, Any]:
    """Analyze an MD trajectory and return computed observables.

    Args:
        topology_path: Path to topology file (PDB, PRMTOP, etc.).
        trajectory_path: Path to trajectory file (DCD, XTC, etc.).
        analyses: List of analysis names to run. Default: all available.

    Returns:
        Dict of analysis_name → results.
    """
    if analyses is None:
        analyses = [
            "rmsd", "rmsf", "radius_of_gyration", "end_to_end_distance",
            "phi_psi", "free_energy_landscape", "cluster_populations",
        ]

    try:
        import mdtraj as md
    except ImportError:
        return {"error": "mdtraj not installed"}

    results = {}
    traj = md.load(trajectory_path, top=topology_path)

    if "rmsd" in analyses:
        rmsd = md.rmsd(traj, traj, frame=0)
        results["rmsd"] = {
            "mean_nm": float(rmsd.mean()),
            "std_nm": float(rmsd.std()),
            "final_nm": float(rmsd[-1]),
            "values": rmsd.tolist(),
        }

    if "rmsf" in analyses:
        rmsf = md.rmsf(traj, traj, frame=0)
        results["rmsf"] = {
            "mean_nm": float(rmsf.mean()),
            "max_nm": float(rmsf.max()),
            "values": rmsf.tolist(),
        }

    if "radius_of_gyration" in analyses:
        rg = md.compute_rg(traj)
        results["radius_of_gyration"] = {
            "mean_nm": float(rg.mean()),
            "std_nm": float(rg.std()),
            "values": rg.tolist(),
        }

    if "end_to_end_distance" in analyses and traj.topology.n_residues > 3:
        try:
            protein = traj.topology.select("protein")
            if len(protein) > 0:
                nterm_idx = traj.topology.atom(protein[0]).index
                cterm_idx = traj.topology.atom(protein[-1]).index
                from numpy.linalg import norm
                import numpy as np
                dists = np.array([norm(traj.xyz[i, cterm_idx] - traj.xyz[i, nterm_idx])
                                  for i in range(traj.n_frames)])
                results["end_to_end_distance"] = {
                    "mean_nm": float(dists.mean()),
                    "std_nm": float(dists.std()),
                }
        except Exception:
            pass

    if "phi_psi" in analyses:
        try:
            phi = md.compute_phi(traj)
            psi = md.compute_psi(traj)
            results["phi_psi"] = {
                "phi_mean_rad": float(phi[1].mean()) if len(phi) > 1 else None,
                "psi_mean_rad": float(psi[1].mean()) if len(psi) > 1 else None,
            }
        except Exception:
            pass

    if "free_energy_landscape" in analyses:
        try:
            phi_indices = md.compute_phi(traj)
            psi_indices = md.compute_psi(traj)
            if len(phi_indices) > 1 and len(psi_indices) > 1:
                import numpy as np
                phi_vals = phi_indices[1]
                psi_vals = psi_indices[1]
                valid = ~(np.isnan(phi_vals) | np.isnan(psi_vals))
                phi_vals = phi_vals[valid]
                psi_vals = psi_vals[valid]
                if len(phi_vals) > 0:
                    hist, xedges, yedges = np.histogram2d(
                        phi_vals, psi_vals, bins=50,
                        range=[[-np.pi, np.pi], [-np.pi, np.pi]],
                    )
                    hist = hist.T
                    hist[hist == 0] = 1
                    from scipy import constants
                    kbt = constants.k * 300 / 4184.0
                    fes = -kbt * np.log(hist)
                    fes -= fes.min()
                    results["free_energy_landscape"] = {
                        "x_centers": ((xedges[:-1] + xedges[1:]) / 2).tolist(),
                        "y_centers": ((yedges[:-1] + yedges[1:]) / 2).tolist(),
                        "fes_kjmol": fes.tolist(),
                        "fes_min_kjmol": float(fes.min()),
                        "fes_max_kjmol": float(fes.max()),
                    }
        except Exception:
            pass

    if "cluster_populations" in analyses and traj.n_frames > 50:
        try:
            import numpy as np
            stride = max(1, traj.n_frames // 200)
            subsampled = traj[::stride]
            distances = np.zeros((subsampled.n_frames, subsampled.n_frames))
            for i in range(subsampled.n_frames):
                distances[i] = md.rmsd(subsampled, subsampled, i)
            from scipy.cluster.hierarchy import fcluster, ward
            linkage = ward(distances)
            labels = fcluster(linkage, t=3, criterion="maxclust")
            unique, counts = np.unique(labels, return_counts=True)
            populations = sorted(
                [{"cluster": int(u), "count": int(c), "fraction": float(c / len(labels))}
                 for u, c in zip(unique, counts)],
                key=lambda x: x["count"], reverse=True,
            )
            results["cluster_populations"] = {
                "n_clusters": int(len(unique)),
                "populations": populations,
            }
        except Exception:
            pass

    results["trajectory_stats"] = {
        "n_frames": int(traj.n_frames),
        "n_atoms": int(traj.n_atoms),
        "timestep_ps": float(traj.timestep) if hasattr(traj, "timestep") else None,
    }

    return results


def parse_energy_log(log_path: str) -> dict[str, Any]:
    """Parse an OpenMM StateDataReporter energy log into structured data.

    Args:
        log_path: Path to the energy.log file.

    Returns:
        Dict with arrays and summary statistics.
    """
    import numpy as np

    with open(log_path) as f:
        header = f.readline().strip()
    columns = [c.strip() for c in header.split(",")]

    data = np.loadtxt(log_path, delimiter=",", skiprows=1)
    if data.ndim == 1:
        data = data.reshape(1, -1)

    result = {"columns": columns, "n_rows": int(data.shape[0])}
    for i, col in enumerate(columns):
        vals = data[:, i]
        result[col] = {
            "mean": float(vals.mean()),
            "std": float(vals.std()),
            "min": float(vals.min()),
            "max": float(vals.max()),
            "values": vals.tolist(),
        }

    # Compute energy drift for NVE or after equilibration
    if "Total Energy (kJ/mole)" in columns:
        idx = columns.index("Total Energy (kJ/mole)")
        total = data[:, idx]
        drift = total[-1] - total[0]
        rms_fluctuation = float(np.std(total[int(len(total) * 0.5):]))
        result["energy_drift"] = {
            "total_drift_kjmol": float(drift),
            "drift_pct": float(abs(drift / total.mean()) * 100) if total.mean() != 0 else 0.0,
            "rms_fluctuation_kjmol": rms_fluctuation,
        }

    if "Temperature (K)" in columns:
        idx = columns.index("Temperature (K)")
        temp = data[:, idx]
        result["temperature_stability"] = {
            "mean_k": float(temp.mean()),
            "std_k": float(temp.std()),
            "target_k": float(temp.mean()),
        }

    return result
