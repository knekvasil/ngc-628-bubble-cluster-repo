#!/usr/bin/env python3
"""P1 observational validation: cluster demographics and rim fractions."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sb_review import config  # noqa: E402
from sb_review.simulation import SimulationConfig, feedback_window  # noqa: E402


def bubble_pair_counts(bubbles: pd.DataFrame, clusters: pd.DataFrame) -> tuple[list, list, list, list]:
    tree = cKDTree(clusters[["x_pc", "y_pc"]].to_numpy(dtype=float))
    inside_flags, rim_flags, both_flags, age_flags = [], [], [], []
    cfg = SimulationConfig()
    for _, bubble in bubbles.iterrows():
        radius = float(bubble["radius_pc"])
        idx = np.array(tree.query_ball_point([bubble["x_pc"], bubble["y_pc"]], radius * 1.9 + 1.0), dtype=int)
        if len(idx) == 0:
            inside_flags.append(False)
            rim_flags.append(False)
            both_flags.append(False)
            age_flags.append(False)
            continue
        d = np.hypot(clusters["x_pc"].to_numpy()[idx] - bubble["x_pc"], clusters["y_pc"].to_numpy()[idx] - bubble["y_pc"])
        inside = idx[d < radius]
        rim = idx[np.abs(d - radius) < 0.3 * radius]
        has_inside = len(inside) > 0
        has_rim = len(rim) > 0
        inside_flags.append(has_inside)
        rim_flags.append(has_rim)
        both_flags.append(has_inside and has_rim)
        age_ok = False
        if has_inside and has_rim:
            ages_in = clusters.iloc[inside]["age_myr"].to_numpy(dtype=float)
            ages_rim = clusters.iloc[rim]["age_myr"].to_numpy(dtype=float)
            for b1 in ages_in:
                for b2 in ages_rim:
                    if b1 <= b2:
                        continue
                    if (b1 - b2) > cfg.birth_offset_max_myr:
                        continue
                    lower, upper = feedback_window(float(b1), float(b2), cfg)
                    if upper > lower:
                        age_ok = True
                        break
                if age_ok:
                    break
        age_flags.append(age_ok)
    return inside_flags, rim_flags, both_flags, age_flags


def main() -> None:
    config.ensure_output_dirs()
    bubbles = pd.read_csv(config.DATA_OUT_DIR / "bubbles_full.csv")
    summary = {}
    for name in ["human", "machine"]:
        clusters = pd.read_csv(config.DATA_OUT_DIR / f"clusters_phangs_{name}.csv")
        clusters = clusters[(clusters["age_myr"] > 0) & (clusters["age_myr"] <= 300)].reset_index(drop=True)
        inside, rim, both, age_ok = bubble_pair_counts(bubbles, clusters)
        n = len(bubbles)
        n_inside = int(np.sum(inside))
        n_rim = int(np.sum(rim))
        n_both = int(np.sum(both))
        summary[name] = {
            "n_clusters": int(len(clusters)),
            "age_median_myr": float(clusters["age_myr"].median()),
            "age_p10_p90_myr": [float(clusters["age_myr"].quantile(0.1)), float(clusters["age_myr"].quantile(0.9))],
            "mass_median_msun": float(clusters["mass_msun"].median()),
            "mass_p10_msun": float(clusters["mass_msun"].quantile(0.1)),
            "n_bubbles": int(n),
            "n_with_inside": n_inside,
            "n_with_rim": n_rim,
            "n_with_both": n_both,
            "fraction_with_inside": n_inside / n,
            "fraction_with_rim": n_rim / n,
            "fraction_with_both": n_both / n,
            "conditional_rim_given_inside": n_rim / n_inside if n_inside else None,
            "n_age_consistent": int(np.sum(age_ok)),
            "fraction_age_consistent_given_both": float(np.sum(age_ok) / n_both) if n_both else None,
        }
        print(name, json.dumps(summary[name], indent=2))

    with open(config.RESULTS_DIR / "p1_validation.json", "w") as handle:
        json.dump(summary, handle, indent=2)

    lines = ["# P1 observational validation", ""]
    for name, record in summary.items():
        lines.extend(
            [
                f"## {name}",
                "",
                f"- Clusters: {record['n_clusters']}",
                f"- Median age: {record['age_median_myr']:.1f} Myr (10–90%: {record['age_p10_p90_myr'][0]:.1f}–{record['age_p10_p90_myr'][1]:.1f})",
                f"- Median mass: {record['mass_median_msun']:.0f} M_sun (10th percentile {record['mass_p10_msun']:.0f})",
                f"- Bubbles with inside cluster: {record['n_with_inside']} / {record['n_bubbles']} ({record['fraction_with_inside']:.3f})",
                f"- Bubbles with rim cluster: {record['n_with_rim']} / {record['n_bubbles']} ({record['fraction_with_rim']:.3f})",
                f"- Bubbles with both: {record['n_with_both']} ({record['fraction_with_both']:.3f})",
                f"- Rim | inside: {record['conditional_rim_given_inside']:.3f}",
                f"- Age-consistent pairs | both: {record['fraction_age_consistent_given_both']:.3f}",
                "",
            ]
        )
    (config.RESULTS_DIR / "p1_validation.md").write_text("\n".join(lines) + "\n")
    print(f"Wrote {config.RESULTS_DIR / 'p1_validation.json'}")
    print(f"Wrote {config.RESULTS_DIR / 'p1_validation.md'}")


if __name__ == "__main__":
    main()
