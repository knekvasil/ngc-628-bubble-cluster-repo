"""Normalised shell/background statistic with null tests.

This replaces the original ``sp3.py`` ratio, which mixed an unnormalised
shell weight with a background density.  Both PDFs here are normalised over
the same Delta domain, and the background is drawn uniformly from the
cluster footprint (convex hull), not from jittered cluster positions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.spatial import ConvexHull, distance_matrix


@dataclass(frozen=True)
class ShellConfig:
    width_fraction: float = 0.3
    softness_fraction: float = 0.2
    delta_min_pc: float = -1200.0
    delta_max_pc: float = 1200.0
    n_grid: int = 2401
    n_random: int = 20000


def delta_grid(cfg: ShellConfig) -> np.ndarray:
    return np.linspace(cfg.delta_min_pc, cfg.delta_max_pc, cfg.n_grid)


def shell_kernel(delta: np.ndarray, radius_pc: float, cfg: ShellConfig) -> np.ndarray:
    sigma = cfg.width_fraction * radius_pc
    softness = cfg.softness_fraction * sigma
    inner = expit((delta + sigma) / softness)
    outer = expit(-(delta - sigma) / softness)
    return inner * outer


def normalized_shell_pdf(delta: np.ndarray, radius_pc: float, grid: np.ndarray, cfg: ShellConfig) -> np.ndarray:
    kernel = shell_kernel(grid, radius_pc, cfg)
    norm = np.trapezoid(kernel, grid)
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError(f"Shell kernel has zero integral for radius {radius_pc}")
    return np.interp(delta, grid, kernel / norm, left=0.0, right=0.0)


def sample_uniform_in_hull(
    x: np.ndarray,
    y: np.ndarray,
    n: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample points uniformly inside the convex hull of (x, y)."""
    points = np.column_stack([x, y])
    hull = ConvexHull(points)
    equations = hull.equations
    xmin, ymin = points.min(axis=0)
    xmax, ymax = points.max(axis=0)
    out = []
    while len(out) < n:
        batch = max(n - len(out), 1000)
        candidates = np.column_stack(
            [
                rng.uniform(xmin, xmax, batch),
                rng.uniform(ymin, ymax, batch),
            ]
        )
        inside = np.all(candidates @ equations[:, :-1].T + equations[:, -1] <= 0, axis=1)
        out.extend(candidates[inside])
    return np.asarray(out[:n])


def background_pdf(delta: np.ndarray, delta_rand: np.ndarray, grid: np.ndarray) -> np.ndarray:
    counts, _ = np.histogram(delta_rand, bins=grid, density=True)
    centres = 0.5 * (grid[:-1] + grid[1:])
    norm = np.trapezoid(counts, centres)
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError("Background PDF has zero integral")
    return np.interp(delta, centres, counts / norm, left=0.0, right=0.0)


def compute_spatial_stats(
    bubbles: pd.DataFrame,
    clusters: pd.DataFrame,
    *,
    cfg: ShellConfig | None = None,
    rng: np.random.Generator | None = None,
) -> dict:
    """Compute normalised E, entropy, per-bubble weights, and diagnostics."""
    cfg = cfg or ShellConfig()
    rng = rng or np.random.default_rng(42)
    grid = delta_grid(cfg)

    bubble_xy = bubbles[["x_pc", "y_pc"]].to_numpy(dtype=float)
    radii = bubbles["radius_pc"].to_numpy(dtype=float)
    cluster_xy = clusters[["x_pc", "y_pc"]].to_numpy(dtype=float)
    if "p_cl" in clusters.columns:
        prior = clusters["p_cl"].fillna(0.0).to_numpy(dtype=float)
    else:
        prior = np.full(len(clusters), 0.5, dtype=float)
    prior = np.clip(prior, 0.0, 1.0)

    distance = distance_matrix(cluster_xy, bubble_xy)
    delta = distance - radii[None, :]

    # Uniform background in the cluster footprint.
    random_points = sample_uniform_in_hull(cluster_xy[:, 0], cluster_xy[:, 1], cfg.n_random, rng)
    delta_random = distance_matrix(random_points, bubble_xy) - radii[None, :]

    n_bubbles = len(bubbles)
    p_ph = np.zeros_like(delta)
    p_ran = np.zeros_like(delta)
    for j in range(n_bubbles):
        p_ph[:, j] = normalized_shell_pdf(delta[:, j], radii[j], grid, cfg)
        p_ran[:, j] = background_pdf(delta[:, j], delta_random[:, j], grid)

    weights = p_ph * prior[:, None] + p_ran * (1.0 - prior[:, None])
    bubble_weights = weights.sum(axis=0)
    total = bubble_weights.sum()
    p = bubble_weights / total if total > 0 else np.full(n_bubbles, 1.0 / n_bubbles)
    entropy = float(-np.sum(p * np.log2(np.maximum(p, 1e-15))))

    numerator = float(np.sum(p_ph * prior[:, None]))
    denominator = float(np.sum(p_ran * (1.0 - prior[:, None])))
    e_ratio = numerator / denominator if denominator > 0 else float("nan")

    return {
        "e_ratio": float(e_ratio),
        "entropy_bits": entropy,
        "entropy_max_bits": float(np.log2(n_bubbles)) if n_bubbles > 1 else 0.0,
        "entropy_fraction": float(entropy / np.log2(n_bubbles)) if n_bubbles > 1 else 1.0,
        "bubble_weights": bubble_weights,
        "normalized_weights": p,
        "p_ph": p_ph,
        "p_ran": p_ran,
        "delta": delta,
        "n_clusters": int(len(clusters)),
        "n_bubbles": int(n_bubbles),
    }


def eligible_bubble_mask(
    bubbles: pd.DataFrame,
    clusters: pd.DataFrame,
    *,
    cfg: ShellConfig | None = None,
) -> np.ndarray:
    """Bubbles with at least one cluster in the shell support region."""
    cfg = cfg or ShellConfig()
    bubble_xy = bubbles[["x_pc", "y_pc"]].to_numpy(dtype=float)
    radii = bubbles["radius_pc"].to_numpy(dtype=float)
    cluster_xy = clusters[["x_pc", "y_pc"]].to_numpy(dtype=float)
    mask = np.zeros(len(bubbles), dtype=bool)
    support = 1.0 + 3.0 * cfg.width_fraction
    for j in range(len(bubbles)):
        distance = np.hypot(cluster_xy[:, 0] - bubble_xy[j, 0], cluster_xy[:, 1] - bubble_xy[j, 1])
        mask[j] = np.any(distance < radii[j] * support + 1.0)
    return mask


def compute_spatial_stats_streaming(
    bubbles: pd.DataFrame,
    clusters: pd.DataFrame,
    *,
    prior: float | np.ndarray = 0.5,
    cfg: ShellConfig | None = None,
    rng: np.random.Generator | None = None,
) -> dict:
    """Memory-efficient version for the full 2,702-bubble catalogue."""
    cfg = cfg or ShellConfig()
    rng = rng or np.random.default_rng(42)
    grid = delta_grid(cfg)
    bubble_xy = bubbles[["x_pc", "y_pc"]].to_numpy(dtype=float)
    radii = bubbles["radius_pc"].to_numpy(dtype=float)
    cluster_xy = clusters[["x_pc", "y_pc"]].to_numpy(dtype=float)
    if np.isscalar(prior):
        prior_arr = np.full(len(clusters), float(prior), dtype=float)
    else:
        prior_arr = np.asarray(prior, dtype=float)
    prior_arr = np.clip(prior_arr, 0.0, 1.0)

    random_points = sample_uniform_in_hull(cluster_xy[:, 0], cluster_xy[:, 1], cfg.n_random, rng)
    weights = np.zeros(len(bubbles), dtype=float)
    e_num = 0.0
    e_den = 0.0
    for j in range(len(bubbles)):
        distance = np.hypot(cluster_xy[:, 0] - bubble_xy[j, 0], cluster_xy[:, 1] - bubble_xy[j, 1])
        delta = distance - radii[j]
        p_ph = normalized_shell_pdf(delta, radii[j], grid, cfg)
        delta_rand = np.hypot(
            random_points[:, 0] - bubble_xy[j, 0],
            random_points[:, 1] - bubble_xy[j, 1],
        ) - radii[j]
        p_ran = background_pdf(delta, delta_rand, grid)
        weights[j] = np.sum(p_ph * prior_arr + p_ran * (1.0 - prior_arr))
        e_num += float(np.sum(p_ph * prior_arr))
        e_den += float(np.sum(p_ran * (1.0 - prior_arr)))

    total = weights.sum()
    p = weights / total if total > 0 else np.full(len(bubbles), 1.0 / len(bubbles))
    entropy = float(-np.sum(p * np.log2(np.maximum(p, 1e-15))))
    return {
        "e_ratio": float(e_num / e_den) if e_den > 0 else float("nan"),
        "entropy_bits": entropy,
        "entropy_max_bits": float(np.log2(len(bubbles))) if len(bubbles) > 1 else 0.0,
        "entropy_fraction": float(entropy / np.log2(len(bubbles))) if len(bubbles) > 1 else 1.0,
        "bubble_weights": weights,
        "normalized_weights": p,
        "n_clusters": int(len(clusters)),
        "n_bubbles": int(len(bubbles)),
    }


def permutation_null_streaming(
    bubbles: pd.DataFrame,
    clusters: pd.DataFrame,
    *,
    prior: float | np.ndarray = 0.5,
    n_iterations: int = 30,
    cfg: ShellConfig | None = None,
    seed: int = 42,
) -> dict:
    cfg = cfg or ShellConfig()
    rng = np.random.default_rng(seed)
    observed = compute_spatial_stats_streaming(
        bubbles, clusters, prior=prior, cfg=cfg, rng=np.random.default_rng(seed)
    )
    e_values = []
    h_values = []
    x = clusters["x_pc"].to_numpy(dtype=float)
    y = clusters["y_pc"].to_numpy(dtype=float)
    for _ in range(n_iterations):
        shuffled = clusters.copy()
        shuffled["x_pc"] = rng.permutation(x)
        shuffled["y_pc"] = rng.permutation(y)
        result = compute_spatial_stats_streaming(
            bubbles, shuffled, prior=prior, cfg=cfg, rng=np.random.default_rng(seed)
        )
        e_values.append(result["e_ratio"])
        h_values.append(result["entropy_bits"])
    e_values = np.asarray(e_values)
    h_values = np.asarray(h_values)
    return {
        "observed_e": float(observed["e_ratio"]),
        "observed_h": float(observed["entropy_bits"]),
        "null_e_mean": float(np.nanmean(e_values)),
        "null_e_std": float(np.nanstd(e_values)),
        "null_e_p_value": float((np.nansum(e_values >= observed["e_ratio"]) + 1) / (n_iterations + 1)),
        "null_h_mean": float(np.nanmean(h_values)),
        "null_h_std": float(np.nanstd(h_values)),
        "null_h_p_value": float((np.nansum(h_values >= observed["entropy_bits"]) + 1) / (n_iterations + 1)),
    }


def permutation_null(
    bubbles: pd.DataFrame,
    clusters: pd.DataFrame,
    *,
    n_iterations: int = 200,
    cfg: ShellConfig | None = None,
    seed: int = 42,
) -> dict:
    """Shuffle cluster x and y independently and recompute E/H."""
    cfg = cfg or ShellConfig()
    rng = np.random.default_rng(seed)
    observed = compute_spatial_stats(bubbles, clusters, cfg=cfg, rng=np.random.default_rng(seed))
    e_values = []
    h_values = []
    x = clusters["x_pc"].to_numpy(dtype=float)
    y = clusters["y_pc"].to_numpy(dtype=float)
    for _ in range(n_iterations):
        shuffled = clusters.copy()
        shuffled["x_pc"] = rng.permutation(x)
        shuffled["y_pc"] = rng.permutation(y)
        result = compute_spatial_stats(bubbles, shuffled, cfg=cfg, rng=np.random.default_rng(seed))
        e_values.append(result["e_ratio"])
        h_values.append(result["entropy_bits"])
    e_values = np.asarray(e_values)
    h_values = np.asarray(h_values)
    return {
        "observed_e": float(observed["e_ratio"]),
        "observed_h": float(observed["entropy_bits"]),
        "null_e_mean": float(np.nanmean(e_values)),
        "null_e_std": float(np.nanstd(e_values)),
        "null_e_p_value": float((np.nansum(e_values >= observed["e_ratio"]) + 1) / (n_iterations + 1)),
        "null_h_mean": float(np.nanmean(h_values)),
        "null_h_std": float(np.nanstd(h_values)),
        "null_h_p_value": float((np.nansum(h_values >= observed["entropy_bits"]) + 1) / (n_iterations + 1)),
    }


def bootstrap_weights(
    bubbles: pd.DataFrame,
    clusters: pd.DataFrame,
    *,
    n_bootstrap: int = 500,
    cfg: ShellConfig | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Bootstrap clusters and return per-bubble weight percentiles."""
    cfg = cfg or ShellConfig()
    rng = np.random.default_rng(seed)
    observed = compute_spatial_stats(bubbles, clusters, cfg=cfg, rng=np.random.default_rng(seed + 1))
    samples = []
    for _ in range(n_bootstrap):
        indices = rng.integers(0, len(clusters), len(clusters))
        result = compute_spatial_stats(
            bubbles,
            clusters.iloc[indices].reset_index(drop=True),
            cfg=cfg,
            rng=np.random.default_rng(seed + 1),
        )
        samples.append(result["bubble_weights"])
    samples = np.asarray(samples)
    return pd.DataFrame(
        {
            "bubble_id": bubbles["bubble_id"].to_numpy(),
            "weight": observed["bubble_weights"],
            "weight_p16": np.percentile(samples, 16, axis=0),
            "weight_p50": np.percentile(samples, 50, axis=0),
            "weight_p84": np.percentile(samples, 84, axis=0),
            "fraction": observed["normalized_weights"],
        }
    ).sort_values("weight", ascending=False)
