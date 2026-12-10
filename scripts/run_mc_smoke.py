#!/usr/bin/env python3
"""Run a small, deterministic smoke test of the new Monte Carlo engine.

This is not a publication result.  It validates the data/MC plumbing and
produces a baseline table for the next iteration.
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
    run_factorial,
    simulate_bubble_trigger,
    summarize_bubble_results,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--factorial-pairs", type=int, default=1000)
    parser.add_argument("--bubble-pairs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    config.ensure_output_dirs()

    bubbles = pd.read_csv(config.DATA_OUT_DIR / "bubbles_full.csv")
    clusters_raw = pd.read_csv(config.DATA_OUT_DIR / "clusters_phangs_machine.csv")
    curve = load_rotation_curve()

    cfg = SimulationConfig(
        seed=args.seed,
        n_pairs=args.factorial_pairs,
        t_young_myr=5.0,
        t_feedback_min_myr=5.0,
        t_feedback_max_myr=40.0,
        birth_sigma_myr=10.0,
        birth_offset_max_myr=40.0,
        bubble_radius_mode="static",
    )
    clusters = prepare_clusters(clusters_raw, curve, cfg)

    bubble_results = simulate_bubble_trigger(
        bubbles,
        clusters,
        cfg=cfg,
        pairs_per_bubble=args.bubble_pairs,
        clean_only=True,
    )
    bubble_results.to_csv(config.RESULTS_DIR / "mc_smoke.csv", index=False)

    factorial = run_factorial(clusters, r_test_pc=200.0, cfg=cfg)
    factorial.to_csv(config.RESULTS_DIR / "mc_factorial.csv", index=False)

    summary = {
        "config": {
            "seed": cfg.seed,
            "n_pairs": cfg.n_pairs,
            "pairs_per_bubble": args.bubble_pairs,
            "t_young_myr": cfg.t_young_myr,
            "t_feedback_min_myr": cfg.t_feedback_min_myr,
            "t_feedback_max_myr": cfg.t_feedback_max_myr,
            "birth_sigma_myr": cfg.birth_sigma_myr,
            "birth_offset_max_myr": cfg.birth_offset_max_myr,
            "bubble_radius_mode": cfg.bubble_radius_mode,
        },
        "n_clusters_used": int(len(clusters)),
        "n_bubbles_input": int(len(bubbles)),
        "bubble_scenario": summarize_bubble_results(bubble_results),
        "factorial": factorial.to_dict(orient="records"),
    }
    with open(config.RESULTS_DIR / "mc_smoke_summary.json", "w") as handle:
        json.dump(summary, handle, indent=2)

    print(json.dumps(summary, indent=2))
    print(f"\nWrote {config.RESULTS_DIR / 'mc_smoke.csv'}")
    print(f"Wrote {config.RESULTS_DIR / 'mc_factorial.csv'}")
    print(f"Wrote {config.RESULTS_DIR / 'mc_smoke_summary.json'}")


if __name__ == "__main__":
    main()
