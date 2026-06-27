"""Statistical analysis tools for MD simulation data."""

from typing import Any
import numpy as np


def block_averaging(data: list[float], min_blocks: int = 5) -> dict[str, Any]:
    """Compute block averages for convergence assessment.

    Divides the data into increasingly larger blocks and computes the
    standard error of the mean for each block size. If the standard error
    plateaus, the data has converged.

    Args:
        data: 1D array of scalar observables.
        min_blocks: Minimum number of blocks for the largest block size.

    Returns:
        Dict with block_sizes, sem_per_block, converged estimate.
    """
    n = len(data)
    if n < min_blocks * 2:
        return {"error": f"Need at least {min_blocks * 2} data points, got {n}"}

    arr = np.array(data, dtype=np.float64)
    results = {"global_mean": float(arr.mean()), "global_std": float(arr.std()),
               "n_samples": n, "block_sizes": [], "sem_per_block": []}

    max_block_size = n // min_blocks
    block_sizes = []
    size = 1
    while size <= max_block_size:
        n_blocks = n // size
        if n_blocks >= min_blocks:
            block_means = arr[:n_blocks * size].reshape(n_blocks, size).mean(axis=1)
            sem = float(block_means.std(ddof=1) / np.sqrt(n_blocks))
            block_sizes.append(size)
            results["block_sizes"].append(size)
            results["sem_per_block"].append(sem)
        size *= 2

    if results["sem_per_block"]:
        results["converged_sem"] = results["sem_per_block"][-1]
        results["is_converged"] = (
            len(results["sem_per_block"]) >= 2
            and abs(results["sem_per_block"][-1] - results["sem_per_block"][-2])
            < 0.1 * results["sem_per_block"][-1]
        )
    return results


def bootstrap_ci(data: list[float], n_bootstrap: int = 1000, ci: float = 0.95) -> dict[str, Any]:
    """Compute bootstrap confidence interval for the mean.

    Args:
        data: 1D array of scalar observables.
        n_bootstrap: Number of bootstrap resamples.
        ci: Confidence interval level (0-1).

    Returns:
        Dict with mean, ci_lower, ci_upper, ci_width.
    """
    arr = np.array(data, dtype=np.float64)
    n = len(arr)
    rng = np.random.default_rng(42)
    means = np.empty(n_bootstrap)
    for i in range(n_bootstrap):
        sample = rng.choice(arr, size=n, replace=True)
        means[i] = sample.mean()

    alpha = (1 - ci) / 2
    ci_lower = float(np.percentile(means, alpha * 100))
    ci_upper = float(np.percentile(means, (1 - alpha) * 100))

    return {
        "mean": float(arr.mean()),
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "ci_width": ci_upper - ci_lower,
        "ci_width_pct": float((ci_upper - ci_lower) / abs(arr.mean()) * 100) if arr.mean() != 0 else float("inf"),
        "n_bootstrap": n_bootstrap,
        "ci_level": ci,
    }


def check_energy_conservation(
    energy_values: list[float],
    drift_threshold_pct: float = 2.0,
) -> dict[str, Any]:
    """Check if total energy is conserved within threshold.

    Args:
        energy_values: Total energy values over the trajectory.
        drift_threshold_pct: Maximum acceptable drift as percentage of mean.

    Returns:
        Dict with drift analysis and pass/fail.
    """
    arr = np.array(energy_values, dtype=np.float64)
    mean_e = arr.mean()
    drift = arr[-1] - arr[0]
    drift_pct = abs(drift / mean_e * 100) if mean_e != 0 else 0.0

    # RMS fluctuation around mean (use second half for equilibration-safe metric)
    half = len(arr) // 2
    rms_fluctuation = float(np.std(arr[half:]))

    return {
        "mean_energy": float(mean_e),
        "drift": float(drift),
        "drift_pct": float(drift_pct),
        "rms_fluctuation": float(rms_fluctuation),
        "passed": drift_pct <= drift_threshold_pct,
        "threshold_pct": drift_threshold_pct,
    }


def check_temperature_stability(
    temperature_values: list[float],
    target_k: float = 300.0,
    tolerance_k: float = 10.0,
) -> dict[str, Any]:
    """Check temperature stability in NVT/NPT ensemble.

    Args:
        temperature_values: Temperature values over the trajectory.
        target_k: Target temperature in Kelvin.
        tolerance_k: Maximum acceptable deviation from target.

    Returns:
        Dict with stability analysis and pass/fail.
    """
    arr = np.array(temperature_values, dtype=np.float64)
    mean_t = arr.mean()
    std_t = arr.std()

    return {
        "target_k": target_k,
        "mean_k": float(mean_t),
        "std_k": float(std_t),
        "deviation_k": float(abs(mean_t - target_k)),
        "passed": abs(mean_t - target_k) <= tolerance_k,
        "tolerance_k": tolerance_k,
    }
