"""Monte Carlo engine for the NGC 628 revision.

Key changes relative to the original ``m3.py``:

- the primary scenario is a *bubble* scenario: Gen 1 is drawn from clusters
  inside a bubble and Gen 2 from clusters on that bubble's rim;
- orbits are integrated backward from present-day positions to birth;
- cluster ages come from per-cluster observed age PDFs, not from a
  population age distribution relabelled as a lifetime;
- the age condition is a feedback-age window (default 5–40 Myr), not
  "within 5 Myr of dissolution";
- the local/global and correlated/uncorrelated scenarios form a factorial
  design, so spatial locality is not confounded with birth-time correlation.

Everything is seeded and import-safe: importing this module performs no I/O
and runs no simulation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from . import config
from .kinematics import RotationCurve, position_at_lookback


@dataclass(frozen=True)
class SimulationConfig:
    """Configuration for the revision Monte Carlo."""

    seed: int = 42
    n_pairs: int = 1000
    dt_myr: float = 0.1
    t_young_myr: float = 5.0
    t_feedback_min_myr: float = 5.0
    t_feedback_max_myr: float = 40.0
    birth_sigma_myr: float = 10.0
    birth_offset_max_myr: float = 40.0
    shell_width_fraction: float = 0.3
    local_k: int = 10
    max_age_myr: float = 300.0
    rotation_sign: float = -1.0
    bubble_radius_mode: str = "static"  # "static", "expanding", "velocity", or "feedback"
    expansion_velocity_kms: float = 8.0
    feedback_expansion_index: float = 0.6  # R ~ tau^alpha; 0.6 is energy-driven
    age_sampling: str = "lognormal"  # "lognormal" or "observed"
    max_time_steps: int = 20000


@dataclass
class ClusterArrays:
    """Numeric arrays for fast Monte Carlo sampling."""

    ids: np.ndarray
    x: np.ndarray
    y: np.ndarray
    age: np.ndarray
    age_err: np.ndarray
    age_log_mu: np.ndarray
    age_log_sigma: np.ndarray
    mass: np.ndarray
    omega: np.ndarray
    catalogue: np.ndarray
    frame: pd.DataFrame = field(repr=False)

    def __len__(self) -> int:
        return len(self.x)


def prepare_clusters(frame: pd.DataFrame, curve: RotationCurve, cfg: SimulationConfig) -> ClusterArrays:
    """Filter and pre-compute cluster arrays."""
    required = {"x_pc", "y_pc", "age_myr"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Cluster frame missing columns: {sorted(missing)}")

    data = frame.copy()
    data = data[
        np.isfinite(data["x_pc"])
        & np.isfinite(data["y_pc"])
        & np.isfinite(data["age_myr"])
        & (data["age_myr"] > 0)
        & (data["age_myr"] <= cfg.max_age_myr)
    ].reset_index(drop=True)

    age = data["age_myr"].to_numpy(dtype=float)
    age_err = data["age_err_myr"].to_numpy(dtype=float) if "age_err_myr" in data else 0.25 * age
    age_err = np.where(np.isfinite(age_err) & (age_err > 0), age_err, 0.25 * age)
    # Lognormal age distribution: median = observed age, coefficient of
    # variation = age_err / age.
    # Cap extreme fractional age errors (some catalogue errors exceed the
    # age itself) so the lognormal draw stays physically plausible.
    cv = np.clip(age_err / age, 1e-3, 2.0)
    sigma_log = np.sqrt(np.log1p(cv**2))
    mu_log = np.log(age) - 0.5 * sigma_log**2

    x = data["x_pc"].to_numpy(dtype=float)
    y = data["y_pc"].to_numpy(dtype=float)
    omega = curve.omega(x, y, rotation_sign=cfg.rotation_sign)

    mass = data["mass_msun"].to_numpy(dtype=float) if "mass_msun" in data else np.full(len(data), np.nan)
    catalogue = data["catalogue"].astype(str).to_numpy() if "catalogue" in data else np.full(len(data), "unknown", dtype=object)
    return ClusterArrays(
        ids=data["cluster_id"].astype(str).to_numpy() if "cluster_id" in data else np.arange(len(data)).astype(str),
        x=x,
        y=y,
        age=age,
        age_err=age_err,
        age_log_mu=mu_log,
        age_log_sigma=sigma_log,
        mass=mass,
        omega=omega,
        catalogue=catalogue,
        frame=data,
    )


def prepare_bubbles(frame: pd.DataFrame, *, clean_only: bool = True) -> pd.DataFrame:
    """Filter bubble frame to usable rows."""
    data = frame.copy()
    data = data[
        np.isfinite(data["x_pc"])
        & np.isfinite(data["y_pc"])
        & np.isfinite(data["radius_pc"])
        & (data["radius_pc"] > 0)
    ].reset_index(drop=True)
    if clean_only and "selected_clean" in data.columns:
        data = data[data["selected_clean"].astype(bool)].reset_index(drop=True)
    return data


def sample_age(
    rng: np.random.Generator,
    clusters: ClusterArrays,
    index: int,
    cfg: SimulationConfig | None = None,
) -> float:
    """Return an age, either the observed value or a lognormal draw."""
    if cfg is not None and cfg.age_sampling == "observed":
        return float(clusters.age[index])
    value = rng.lognormal(clusters.age_log_mu[index], clusters.age_log_sigma[index])
    return float(np.clip(value, 0.1, 2000.0))


def feedback_window(
    b1: float,
    b2: float,
    cfg: SimulationConfig,
) -> tuple[float, float]:
    """Lookback-time window in which one cluster is young and the other is in feedback.

    ``b1`` and ``b2`` are present-day lookback ages.  The older cluster is
    treated as Gen 1 (feedback) and the younger as Gen 2 (young).
    """
    older = max(b1, b2)
    younger = min(b1, b2)
    lower = max(0.0, younger - cfg.t_young_myr, older - cfg.t_feedback_max_myr)
    upper = min(younger, older - cfg.t_feedback_min_myr)
    return lower, upper


def alive_window(b1: float, b2: float) -> tuple[float, float]:
    return 0.0, min(b1, b2)


def _time_grid(lower: float, upper: float, cfg: SimulationConfig) -> np.ndarray:
    if upper <= lower:
        return np.empty(0, dtype=float)
    n_steps = int(np.ceil((upper - lower) / cfg.dt_myr))
    n_steps = max(1, min(n_steps, cfg.max_time_steps))
    return np.linspace(lower, upper, n_steps + 1)


def pair_interaction_duration(
    clusters: ClusterArrays,
    i: int,
    j: int,
    b1: float,
    b2: float,
    *,
    r_test_pc: float,
    feedback: bool,
    cfg: SimulationConfig,
) -> float:
    """Duration (Myr) for which two cluster orbits are within ``r_test_pc``."""
    if feedback:
        lower, upper = feedback_window(b1, b2, cfg)
    else:
        lower, upper = alive_window(b1, b2)
    t_grid = _time_grid(lower, upper, cfg)
    if len(t_grid) == 0:
        return 0.0
    x1, y1 = position_at_lookback(clusters.x[i], clusters.y[i], clusters.omega[i], t_grid)
    x2, y2 = position_at_lookback(clusters.x[j], clusters.y[j], clusters.omega[j], t_grid)
    distance = np.hypot(x1 - x2, y1 - y2)
    close = distance < r_test_pc
    if feedback:
        # Enforce the age conditions explicitly, including the boundary.
        age1 = b1 - t_grid
        age2 = b2 - t_grid
        feedback1 = (age1 >= cfg.t_feedback_min_myr) & (age1 <= cfg.t_feedback_max_myr)
        feedback2 = (age2 >= cfg.t_feedback_min_myr) & (age2 <= cfg.t_feedback_max_myr)
        young1 = age1 < cfg.t_young_myr
        young2 = age2 < cfg.t_young_myr
        close = close & ((feedback1 & young2) | (feedback2 & young1))
    return float(np.count_nonzero(close) * cfg.dt_myr)


def simulate_pair_scenario(
    clusters: ClusterArrays,
    *,
    r_test_pc: float,
    local: bool,
    correlated: bool,
    feedback: bool,
    cfg: SimulationConfig,
    rng: np.random.Generator | None = None,
) -> dict:
    """Run a cluster-pair scenario (the old G/L comparison, corrected)."""
    rng = rng or np.random.default_rng(cfg.seed)
    n = len(clusters)
    if n < 2:
        raise ValueError("Need at least two clusters")
    tree = cKDTree(np.column_stack([clusters.x, clusters.y])) if local else None

    n_hits = 0
    durations = []
    for _ in range(cfg.n_pairs):
        i = int(rng.integers(0, n))
        if local:
            k = min(cfg.local_k + 1, n)
            _, indices = tree.query([clusters.x[i], clusters.y[i]], k=k)
            neighbours = np.atleast_1d(indices)[1:]
            j = int(rng.choice(neighbours))
        else:
            j = int(rng.integers(0, n))

        b1 = sample_age(rng, clusters, i, cfg)
        if correlated:
            # Gen 2 is younger than Gen 1 by a Gaussian offset.
            b2 = max(0.1, b1 - abs(rng.normal(0.0, cfg.birth_sigma_myr)))
        else:
            b2 = sample_age(rng, clusters, j, cfg)

        duration = pair_interaction_duration(
            clusters,
            i,
            j,
            b1,
            b2,
            r_test_pc=r_test_pc,
            feedback=feedback,
            cfg=cfg,
        )
        if duration > 0:
            n_hits += 1
            durations.append(duration)

    return {
        "scenario": f"{'local' if local else 'global'}_{'correlated' if correlated else 'uncorrelated'}_"
        f"{'feedback' if feedback else 'simple'}",
        "r_test_pc": float(r_test_pc),
        "n_pairs": int(cfg.n_pairs),
        "n_interacting": int(n_hits),
        "p_interaction": float(n_hits / cfg.n_pairs),
        "mean_interaction_time_myr": float(np.mean(durations)) if durations else 0.0,
        "median_interaction_time_myr": float(np.median(durations)) if durations else 0.0,
    }


def run_factorial(
    clusters: ClusterArrays,
    *,
    r_test_pc: float,
    cfg: SimulationConfig,
) -> pd.DataFrame:
    """Run the 2 x 2 x 2 factorial design."""
    rows = []
    for local in (False, True):
        for correlated in (False, True):
            for feedback in (False, True):
                rng = np.random.default_rng(cfg.seed + 1000 * int(local) + 100 * int(correlated) + int(feedback))
                rows.append(
                    simulate_pair_scenario(
                        clusters,
                        r_test_pc=r_test_pc,
                        local=local,
                        correlated=correlated,
                        feedback=feedback,
                        cfg=cfg,
                        rng=rng,
                    )
                )
    return pd.DataFrame(rows)


def _bubble_candidates(
    bubbles: pd.DataFrame,
    clusters: ClusterArrays,
    cfg: SimulationConfig,
    *,
    require_inside: bool = True,
) -> list[dict]:
    """For each bubble, find clusters inside and on the rim at the present day.

    ``require_inside=False`` is used by the hypothetical-progenitor model,
    which only needs an observed rim cluster.
    """
    tree = cKDTree(np.column_stack([clusters.x, clusters.y]))
    candidates: list[dict] = []
    for _, bubble in bubbles.iterrows():
        radius = float(bubble["radius_pc"])
        if not np.isfinite(radius) or radius <= 0:
            continue
        centre = np.array([bubble["x_pc"], bubble["y_pc"]], dtype=float)
        search_radius = radius * (1.0 + cfg.shell_width_fraction) + 1.0
        indices = np.array(tree.query_ball_point(centre, search_radius), dtype=int)
        if len(indices) == 0:
            continue
        distance = np.hypot(clusters.x[indices] - centre[0], clusters.y[indices] - centre[1])
        inside = indices[distance < radius]
        rim = indices[np.abs(distance - radius) < cfg.shell_width_fraction * radius]
        if len(rim) == 0:
            continue
        if require_inside and len(inside) == 0:
            continue
        candidates.append(
            {
                "bubble_id": bubble["bubble_id"],
                "x_pc": centre[0],
                "y_pc": centre[1],
                "radius_pc": radius,
                "inside": inside,
                "rim": rim,
                "n_inside": int(len(inside)),
                "n_rim": int(len(rim)),
            }
        )
    return candidates


def _shell_radius(radius_pc: float, b1: float, t: np.ndarray, cfg: SimulationConfig) -> np.ndarray:
    if cfg.bubble_radius_mode == "static":
        return np.full_like(t, radius_pc, dtype=float)
    if cfg.bubble_radius_mode == "expanding":
        if b1 <= 0:
            return np.zeros_like(t, dtype=float)
        return np.clip(radius_pc * (1.0 - t / b1), 0.0, None)
    if cfg.bubble_radius_mode == "velocity":
        velocity_pc_myr = cfg.expansion_velocity_kms * config.KM_S_TO_PC_PER_MYR
        return np.clip(radius_pc - velocity_pc_myr * t, 0.0, None)
    if cfg.bubble_radius_mode == "feedback":
        # Self-similar feedback-driven expansion: R(t) ~ tau^alpha, where
        # tau = b1 - t is the time since the progenitor formed.  alpha=0.6
        # is the energy-driven Weaver et al. (1977) scaling; 0.5 is closer
        # to a momentum-driven snowplow.
        if b1 <= 0:
            return np.zeros_like(t, dtype=float)
        tau = np.clip(b1 - t, 0.0, None)
        return radius_pc * (tau / b1) ** cfg.feedback_expansion_index
    raise ValueError(f"Unknown bubble_radius_mode: {cfg.bubble_radius_mode}")


def simulate_bubble_trigger(
    bubbles: pd.DataFrame,
    clusters: ClusterArrays,
    *,
    cfg: SimulationConfig,
    pairs_per_bubble: int = 20,
    clean_only: bool = True,
    bubble_age_by_bubble: dict[int, float] | None = None,
    bubble_age_scatter_dex: float = 0.0,
) -> pd.DataFrame:
    """Run the physically motivated bubble-trigger scenario.

    For each eligible bubble, draw ``pairs_per_bubble`` Gen 1 / Gen 2
    candidates.  A pair counts if, at some lookback time in the overlap of
    (a) Gen 1 feedback age, (b) Gen 2 young age, and (c) both alive, the
    Gen 1 cluster is inside the bubble and the Gen 2 cluster is on the
    shell ``R(t)``.

    ``bubble_age_by_bubble`` optionally replaces the bubble age used in the
    shell history with an independent estimate (e.g. Ck+2026 ``t25``) for
    selected bubbles.  Bubbles not in the mapping keep ``bubble_age = b1``.
    ``bubble_age_scatter_dex`` adds lognormal scatter around the mapped age.
    """
    bubbles = prepare_bubbles(bubbles, clean_only=clean_only)
    candidates = _bubble_candidates(bubbles, clusters, cfg)
    if not candidates:
        return pd.DataFrame(
            columns=[
                "bubble_id",
                "radius_pc",
                "n_inside",
                "n_rim",
                "n_pairs",
                "n_interacting",
                "p_interaction",
                "mean_interaction_time_myr",
            ]
        )

    rng = np.random.default_rng(cfg.seed)
    rng_bubble_age = np.random.default_rng(cfg.seed + 1009)
    rows = []
    for cand in candidates:
        n_hits = 0
        durations = []
        mapped_age = None
        if bubble_age_by_bubble is not None:
            try:
                mapped_age = float(bubble_age_by_bubble[int(cand["bubble_id"])])
            except (KeyError, TypeError, ValueError):
                mapped_age = None
        for _ in range(pairs_per_bubble):
            i = int(rng.choice(cand["inside"]))
            j = int(rng.choice(cand["rim"]))
            b1 = sample_age(rng, clusters, i, cfg)
            b2 = sample_age(rng, clusters, j, cfg)
            # Gen 1 must be the older cluster and the offset must be plausible.
            if b1 <= b2:
                continue
            if (b1 - b2) > cfg.birth_offset_max_myr:
                continue
            bubble_age = b1
            if mapped_age is not None:
                if bubble_age_scatter_dex > 0:
                    sigma_log = bubble_age_scatter_dex * np.log(10.0)
                    bubble_age = float(
                        rng_bubble_age.lognormal(
                            mean=np.log(mapped_age), sigma=sigma_log
                        )
                    )
                else:
                    bubble_age = mapped_age
            lower, upper = feedback_window(b1, b2, cfg)
            t_grid = _time_grid(lower, upper, cfg)
            if len(t_grid) == 0:
                continue

            x1, y1 = position_at_lookback(clusters.x[i], clusters.y[i], clusters.omega[i], t_grid)
            x2, y2 = position_at_lookback(clusters.x[j], clusters.y[j], clusters.omega[j], t_grid)
            radius_t = _shell_radius(cand["radius_pc"], bubble_age, t_grid, cfg)
            d1 = np.hypot(x1 - cand["x_pc"], y1 - cand["y_pc"])
            d2 = np.hypot(x2 - cand["x_pc"], y2 - cand["y_pc"])
            inside = d1 < radius_t
            rim = np.abs(d2 - radius_t) < cfg.shell_width_fraction * radius_t
            age1 = b1 - t_grid
            age2 = b2 - t_grid
            feedback = (age1 >= cfg.t_feedback_min_myr) & (age1 <= cfg.t_feedback_max_myr)
            young = age2 < cfg.t_young_myr
            valid = inside & rim & feedback & young
            if np.any(valid):
                n_hits += 1
                durations.append(float(np.count_nonzero(valid) * cfg.dt_myr))

        rows.append(
            {
                "bubble_id": cand["bubble_id"],
                "radius_pc": cand["radius_pc"],
                "n_inside": cand["n_inside"],
                "n_rim": cand["n_rim"],
                "n_pairs": int(pairs_per_bubble),
                "n_interacting": int(n_hits),
                "p_interaction": float(n_hits / pairs_per_bubble),
                "mean_interaction_time_myr": float(np.mean(durations)) if durations else 0.0,
            }
        )
    return pd.DataFrame(rows).sort_values("radius_pc").reset_index(drop=True)


def simulate_bubble_trigger_hypothetical(
    bubbles: pd.DataFrame,
    clusters: ClusterArrays,
    *,
    cfg: SimulationConfig,
    progenitor_ages_myr: np.ndarray,
    pairs_per_bubble: int = 20,
    clean_only: bool = True,
    progenitor_offset_fraction: float = 0.0,
    birth_offset_max_myr: float | None = None,
) -> pd.DataFrame:
    """Bubble-trigger model with a hypothetical (unobserved) progenitor.

    This is the Option B counterpart to :func:`simulate_bubble_trigger`.
    Instead of drawing Gen 1 from observed clusters inside the bubble, we
    place a progenitor at the bubble centre (or at a small radial offset) and
    draw its age from ``progenitor_ages_myr``.  Gen 2 is still drawn from the
    observed rim clusters.  The bubble radius history uses the progenitor age,
    not the age of an observed inside cluster.

    The progenitor is assumed to exist; this model therefore measures the
    probability that a plausible progenitor could pair with an observed rim
    cluster, not the probability that a progenitor is present.
    """
    ages = np.asarray(progenitor_ages_myr, dtype=float)
    ages = ages[np.isfinite(ages) & (ages > 0)]
    if len(ages) == 0:
        raise ValueError("progenitor_ages_myr must contain at least one positive age")

    bubbles = prepare_bubbles(bubbles, clean_only=clean_only)
    candidates = _bubble_candidates(bubbles, clusters, cfg, require_inside=False)
    if not candidates:
        return pd.DataFrame(
            columns=[
                "bubble_id",
                "radius_pc",
                "n_inside",
                "n_rim",
                "n_pairs",
                "n_interacting",
                "p_interaction",
                "mean_interaction_time_myr",
            ]
        )

    rng = np.random.default_rng(cfg.seed)
    offset_cap = (
        float(cfg.birth_offset_max_myr)
        if birth_offset_max_myr is None
        else float(birth_offset_max_myr)
    )
    rows = []
    for cand in candidates:
        n_hits = 0
        durations = []
        for _ in range(pairs_per_bubble):
            b1 = float(rng.choice(ages))
            j = int(rng.choice(cand["rim"]))
            b2 = sample_age(rng, clusters, j, cfg)
            if b1 <= b2:
                continue
            if (b1 - b2) > offset_cap:
                continue

            lower, upper = feedback_window(b1, b2, cfg)
            t_grid = _time_grid(lower, upper, cfg)
            if len(t_grid) == 0:
                continue

            # The progenitor is a fixed point relative to the bubble centre.
            # A non-zero offset is a small positional-uncertainty test.
            if progenitor_offset_fraction > 0:
                offset = progenitor_offset_fraction * cand["radius_pc"] * np.sqrt(rng.random())
                angle = rng.uniform(0.0, 2.0 * np.pi)
                x1 = cand["x_pc"] + offset * np.cos(angle)
                y1 = cand["y_pc"] + offset * np.sin(angle)
            else:
                x1 = cand["x_pc"]
                y1 = cand["y_pc"]

            x2, y2 = position_at_lookback(
                clusters.x[j], clusters.y[j], clusters.omega[j], t_grid
            )
            radius_t = _shell_radius(cand["radius_pc"], b1, t_grid, cfg)
            d1 = np.hypot(x1 - cand["x_pc"], y1 - cand["y_pc"])
            d2 = np.hypot(x2 - cand["x_pc"], y2 - cand["y_pc"])
            inside = d1 < radius_t
            rim = np.abs(d2 - radius_t) < cfg.shell_width_fraction * radius_t
            age1 = b1 - t_grid
            age2 = b2 - t_grid
            feedback = (age1 >= cfg.t_feedback_min_myr) & (age1 <= cfg.t_feedback_max_myr)
            young = age2 < cfg.t_young_myr
            valid = inside & rim & feedback & young
            if np.any(valid):
                n_hits += 1
                durations.append(float(np.count_nonzero(valid) * cfg.dt_myr))

        rows.append(
            {
                "bubble_id": cand["bubble_id"],
                "radius_pc": cand["radius_pc"],
                "n_inside": cand["n_inside"],
                "n_rim": cand["n_rim"],
                "n_pairs": int(pairs_per_bubble),
                "n_interacting": int(n_hits),
                "p_interaction": float(n_hits / pairs_per_bubble),
                "mean_interaction_time_myr": float(np.mean(durations)) if durations else 0.0,
            }
        )
    return pd.DataFrame(rows).sort_values("radius_pc").reset_index(drop=True)


def summarize_bubble_results(results: pd.DataFrame) -> dict:
    if results.empty:
        return {"n_bubbles": 0}
    weights = results["n_pairs"].to_numpy(dtype=float)
    p = results["p_interaction"].to_numpy(dtype=float)
    return {
        "n_bubbles": int(len(results)),
        "n_bubbles_with_any_interaction": int((p > 0).sum()),
        "mean_p_interaction_unweighted": float(np.mean(p)),
        "weighted_p_interaction": float(np.sum(p * weights) / np.sum(weights)),
        "median_p_interaction": float(np.median(p)),
        "radius_pc_min": float(results["radius_pc"].min()),
        "radius_pc_median": float(results["radius_pc"].median()),
        "radius_pc_max": float(results["radius_pc"].max()),
    }
