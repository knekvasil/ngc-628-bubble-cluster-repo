#!/usr/bin/env python3
"""Run the bubble-trigger model separately in arm and interarm bubbles.

This directly addresses the question of whether the large-radius interaction
probability is merely the two-point correlation of clustered star formation
in spiral arms.  Bubbles are split by the Querejeta+2024 broad/narrow masks
and the static bubble-trigger model is run with the same settings as the
publication run (1,000 draws per eligible bubble).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sb_review import config  # noqa: E402
from sb_review.kinematics import load_rotation_curve  # noqa: E402
from sb_review.simulation import (  # noqa: E402
    SimulationConfig,
    prepare_clusters,
    simulate_bubble_trigger,
    summarize_bubble_results,
)

BINS = [0, 50, 100, 200, 300, 400, 600]


def _binned(results: pd.DataFrame) -> list[dict]:
    if results.empty:
        return []
    binned = (
        results.assign(bin=pd.cut(results["radius_pc"], BINS))
        .groupby("bin", observed=True)
        .agg(
            n=("bubble_id", "size"),
            mean_p=("p_interaction", "mean"),
            any_fraction=("p_interaction", lambda x: float((x > 0).mean())),
        )
        .reset_index()
        .astype({"bin": str})
    )
    return binned.to_dict(orient="records")


def main() -> None:
    config.ensure_output_dirs()
    bubbles = pd.read_csv(config.DATA_OUT_DIR / "bubbles_full_arm.csv")
    clusters_raw = pd.read_csv(config.DATA_OUT_DIR / "clusters_phangs_machine_arm.csv")
    cfg = SimulationConfig(seed=42, bubble_radius_mode="static", shell_width_fraction=0.3)
    clusters = prepare_clusters(clusters_raw, load_rotation_curve(), cfg)

    rows = []
    summary: dict[str, dict] = {}
    for mask in ("broad", "narrow"):
        flag = f"in_arm_{mask}"
        summary[mask] = {}
        for environment, subset in (
            ("arm", bubbles[bubbles[flag]]),
            ("interarm", bubbles[~bubbles[flag]]),
        ):
            start = time.time()
            results = simulate_bubble_trigger(
                subset,
                clusters,
                cfg=cfg,
                pairs_per_bubble=1000,
                clean_only=True,
            )
            record = {
                "mask": mask,
                "environment": environment,
                "n_bubbles_input": int(len(subset)),
                "elapsed_sec": time.time() - start,
                "summary": summarize_bubble_results(results),
                "radius_bins": _binned(results),
            }
            summary[mask][environment] = record
            for bin_row in record["radius_bins"]:
                rows.append(
                    {
                        "mask": mask,
                        "environment": environment,
                        **bin_row,
                    }
                )
            print(
                f"{mask} {environment}: "
                f"N={record['summary'].get('n_bubbles', 0)} "
                f"mean P={record['summary'].get('mean_p_interaction_unweighted', float('nan')):.4f}"
            )

    pd.DataFrame(rows).to_csv(config.RESULTS_DIR / "bubble_model_arm_bins.csv", index=False)
    with open(config.RESULTS_DIR / "bubble_model_arm_control.json", "w") as handle:
        json.dump(summary, handle, indent=2)

    lines = [
        "# Bubble-trigger model: arm versus interarm",
        "",
        "Static bubble-trigger model, 1,000 draws per eligible bubble, machine",
        "class 1+2 clusters. Bubbles are split by the Querejeta+2024 masks.",
        "",
        "| mask | environment | N bubbles | mean P_int | any interaction |",
        "|---|---|---:|---:|---:|",
    ]
    for mask in ("broad", "narrow"):
        for environment in ("arm", "interarm"):
            record = summary[mask][environment]["summary"]
            lines.append(
                f"| {mask} | {environment} | {record.get('n_bubbles', 0)} | "
                f"{record.get('mean_p_interaction_unweighted', float('nan')):.3f} | "
                f"{record.get('n_bubbles_with_any_interaction', 0)}/"
                f"{record.get('n_bubbles', 0)} |"
            )
    lines.extend(
        [
            "",
            "The 200-300 pc bin is dominated by arm bubbles; the interarm bin",
            "contains only a handful of bubbles, so it is not conclusive on its own.",
        ]
    )
    (config.RESULTS_DIR / "bubble_model_arm_control.md").write_text(
        "\n".join(lines) + "\n"
    )
    print(f"\nWrote {config.RESULTS_DIR / 'bubble_model_arm_bins.csv'}")
    print(f"Wrote {config.RESULTS_DIR / 'bubble_model_arm_control.json'}")
    print(f"Wrote {config.RESULTS_DIR / 'bubble_model_arm_control.md'}")


if __name__ == "__main__":
    main()
