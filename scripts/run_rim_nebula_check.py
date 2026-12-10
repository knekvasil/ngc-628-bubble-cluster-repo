#!/usr/bin/env python3
"""Independent rim star-formation check using the Barnes+2026 nebulae.

The nebula catalogue is an H II-region/shell catalogue, independent of the
optical cluster catalogue.  A nebula near a bubble rim is direct evidence
that the rim is currently active.
"""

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
from sb_review.catalogs import project_to_pc  # noqa: E402
from sb_review.stats import sample_uniform_in_hull  # noqa: E402

NEBULAE = Path(config.ECML_DIR) / "nebulae_barnes2026" / "barnes2026_neb_cat.csv"


def main() -> None:
    config.ensure_output_dirs()
    bubbles = pd.read_csv(config.DATA_OUT_DIR / "bubbles_full.csv")
    nebulae = pd.read_csv(NEBULAE)
    nebulae = nebulae[nebulae["Galaxy"].astype(str).str.replace(" ", "").str.contains("628")].copy()
    nebulae["x_pc"], nebulae["y_pc"], _ = project_to_pc(
        nebulae["RAJ2000"].to_numpy(), nebulae["DEJ2000"].to_numpy()
    )

    tree = cKDTree(bubbles[["x_pc", "y_pc"]].to_numpy(dtype=float))
    distances, indices = tree.query(nebulae[["x_pc", "y_pc"]].to_numpy(dtype=float), k=1)
    nearest = bubbles.iloc[indices].reset_index(drop=True)
    delta = distances - nearest["radius_pc"].to_numpy(dtype=float)
    rim = np.abs(delta) < 0.3 * nearest["radius_pc"].to_numpy(dtype=float)
    inside = distances < nearest["radius_pc"].to_numpy(dtype=float)

    rim_bubble_ids = set(nearest.loc[rim, "bubble_id"].astype(int))
    inside_bubble_ids = set(nearest.loc[inside, "bubble_id"].astype(int))
    all_bubble_ids = set(bubbles["bubble_id"].astype(int))

    rng = np.random.default_rng(42)
    random_rim = []
    for _ in range(200):
        random_points = sample_uniform_in_hull(
            bubbles["x_pc"].to_numpy(), bubbles["y_pc"].to_numpy(), len(nebulae), rng
        )
        rd, ri = tree.query(random_points, k=1)
        rr = bubbles.iloc[ri].reset_index(drop=True)
        random_rim.append(float(np.mean(np.abs(rd - rr["radius_pc"].to_numpy()) < 0.3 * rr["radius_pc"].to_numpy())))
    random_rim = np.asarray(random_rim)

    summary = {
        "n_nebulae": int(len(nebulae)),
        "n_nebulae_rim": int(rim.sum()),
        "n_nebulae_inside": int(inside.sum()),
        "fraction_nebulae_rim": float(rim.mean()),
        "fraction_nebulae_inside": float(inside.mean()),
        "n_bubbles_with_rim_nebula": int(len(rim_bubble_ids)),
        "fraction_bubbles_with_rim_nebula": float(len(rim_bubble_ids) / len(all_bubble_ids)),
        "n_bubbles_with_inside_nebula": int(len(inside_bubble_ids)),
        "fraction_bubbles_with_inside_nebula": float(len(inside_bubble_ids) / len(all_bubble_ids)),
        "median_delta_rim_nebulae_pc": float(np.median(delta[rim])) if rim.any() else None,
        "median_abs_delta_rim_nebulae_pc": float(np.median(np.abs(delta[rim]))) if rim.any() else None,
        "random_rim_fraction_mean": float(random_rim.mean()),
        "random_rim_fraction_std": float(random_rim.std()),
        "rim_p_value": float((np.sum(random_rim >= rim.mean()) + 1) / (len(random_rim) + 1)),
    }
    with open(config.RESULTS_DIR / "rim_nebula_check.json", "w") as handle:
        json.dump(summary, handle, indent=2)

    lines = [
        "# Independent nebular rim check (Barnes+2026)",
        "",
        f"- NGC 628 nebulae: {summary['n_nebulae']}",
        f"- Nebulae within 0.3R of a bubble rim: {summary['n_nebulae_rim']} ({summary['fraction_nebulae_rim']:.3f})",
        f"- Nebulae inside a bubble: {summary['n_nebulae_inside']} ({summary['fraction_nebulae_inside']:.3f})",
        f"- Bubbles with a rim nebula: {summary['n_bubbles_with_rim_nebula']} "
        f"({summary['fraction_bubbles_with_rim_nebula']:.3f} of 2,702)",
        f"- Bubbles with an inside nebula: {summary['n_bubbles_with_inside_nebula']} "
        f"({summary['fraction_bubbles_with_inside_nebula']:.3f})",
        f"- Median rim Δ: {summary['median_delta_rim_nebulae_pc']:.1f} pc "
        f"(median |Δ| {summary['median_abs_delta_rim_nebulae_pc']:.1f} pc)",
        f"- Random-position rim fraction: {summary['random_rim_fraction_mean']:.3f} "
        f"± {summary['random_rim_fraction_std']:.3f} (p={summary['rim_p_value']:.3f})",
        "",
        "The nebula catalogue is independent of the optical cluster catalogue and",
        "traces current star formation / ionized gas, so it provides a useful",
        "cross-check on the optical rim fraction.",
    ]
    (config.RESULTS_DIR / "rim_nebula_check.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"Wrote {config.RESULTS_DIR / 'rim_nebula_check.json'}")


if __name__ == "__main__":
    main()
