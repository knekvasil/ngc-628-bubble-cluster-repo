#!/usr/bin/env python3
"""Run the corrected bubble-trigger model on the full cleaned catalogue.

This is a larger validation run than the smoke test.  It is still not the
final publication run: the number of draws per bubble and the treatment of
the bubble radius history remain model choices to be frozen.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs-per-bubble", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mode", choices=["static", "expanding", "velocity", "feedback"], default="static")
    parser.add_argument("--v-exp", type=float, default=8.0, help="expansion velocity in km/s for velocity mode")
    parser.add_argument("--feedback-index", type=float, default=0.6, help="R ~ tau^alpha exponent for feedback mode")
    parser.add_argument("--age-sampling", choices=["lognormal", "observed"], default="lognormal")
    parser.add_argument("--t-feedback-min", type=float, default=5.0)
    parser.add_argument("--t-feedback-max", type=float, default=40.0)
    parser.add_argument("--t-young", type=float, default=5.0)
    parser.add_argument("--shell-width", type=float, default=0.3)
    args = parser.parse_args()

    config.ensure_output_dirs()
    bubbles = pd.read_csv(config.DATA_OUT_DIR / "bubbles_full.csv")
    clusters_raw = pd.read_csv(config.DATA_OUT_DIR / "clusters_phangs_machine.csv")
    curve = load_rotation_curve()
    cfg = SimulationConfig(
        seed=args.seed,
        bubble_radius_mode=args.mode,
        expansion_velocity_kms=args.v_exp,
        feedback_expansion_index=args.feedback_index,
        age_sampling=args.age_sampling,
        t_feedback_min_myr=args.t_feedback_min,
        t_feedback_max_myr=args.t_feedback_max,
        t_young_myr=args.t_young,
        shell_width_fraction=args.shell_width,
    )
    clusters = prepare_clusters(clusters_raw, curve, cfg)

    results = simulate_bubble_trigger(
        bubbles,
        clusters,
        cfg=cfg,
        pairs_per_bubble=args.pairs_per_bubble,
        clean_only=True,
    )
    suffix = args.mode
    if args.mode == "velocity":
        suffix = f"velocity_v{args.v_exp:g}"
    if args.mode == "feedback":
        suffix = f"feedback_a{args.feedback_index:g}"
    if args.age_sampling != "lognormal":
        suffix = f"{suffix}_{args.age_sampling}"
    if args.t_feedback_max != 40.0:
        suffix = f"{suffix}_tf{args.t_feedback_max:g}"
    if args.t_young != 5.0:
        suffix = f"{suffix}_ty{args.t_young:g}"
    if args.shell_width != 0.3:
        suffix = f"{suffix}_sw{args.shell_width:g}"
    results.to_csv(config.RESULTS_DIR / f"bubble_model_{suffix}.csv", index=False)
    summary = {
        "mode": args.mode,
        "expansion_velocity_kms": args.v_exp,
        "age_sampling": args.age_sampling,
        "t_feedback_min_myr": args.t_feedback_min,
        "t_feedback_max_myr": args.t_feedback_max,
        "t_young_myr": args.t_young,
        "pairs_per_bubble": args.pairs_per_bubble,
        "seed": args.seed,
        "n_clusters_used": int(len(clusters)),
        "summary": summarize_bubble_results(results),
        "radius_bins": (
            results.assign(
                bin=pd.cut(
                    results["radius_pc"],
                    [0, 50, 100, 200, 300, 400, 600],
                )
            )
            .groupby("bin", observed=True)
            .agg(
                n=("bubble_id", "size"),
                mean_p=("p_interaction", "mean"),
                any_fraction=("n_interacting", lambda x: float((x > 0).mean())),
            )
            .reset_index()
            .astype({"bin": str})
            .to_dict(orient="records")
        ),
    }
    with open(config.RESULTS_DIR / f"bubble_model_{suffix}_summary.json", "w") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
