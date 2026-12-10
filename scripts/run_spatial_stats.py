#!/usr/bin/env python3
"""Run the normalised spatial statistic on the legacy c_b sample.

This is the P0.4 replacement for ``sp3.py``.  It reports the all-30 sample,
the clean 20, and the 10 rejected objects separately, with permutation null
tests and a cluster bootstrap.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sb_review import config  # noqa: E402
from sb_review.stats import (  # noqa: E402
    ShellConfig,
    bootstrap_weights,
    compute_spatial_stats,
    permutation_null,
)


def _run_case(name: str, bubbles: pd.DataFrame, clusters: pd.DataFrame, cfg: ShellConfig) -> dict:
    result = compute_spatial_stats(bubbles, clusters, cfg=cfg, rng=None)
    null = permutation_null(bubbles, clusters, n_iterations=100, cfg=cfg, seed=42)
    weights = bootstrap_weights(bubbles, clusters, n_bootstrap=100, cfg=cfg, seed=42)
    weights.insert(0, "case", name)
    return {
        "case": name,
        "n_bubbles": int(len(bubbles)),
        "n_clusters": int(len(clusters)),
        "e_ratio": result["e_ratio"],
        "entropy_bits": result["entropy_bits"],
        "entropy_max_bits": result["entropy_max_bits"],
        "entropy_fraction": result["entropy_fraction"],
        "null": null,
        "weights": weights,
    }


def main() -> None:
    config.ensure_output_dirs()
    cfg = ShellConfig(n_random=5000, n_grid=1201)

    bubbles = pd.read_csv(config.DATA_OUT_DIR / "bubbles_legacy.csv")
    clusters = pd.read_csv(config.DATA_OUT_DIR / "clusters_legacy.csv")

    cases = {
        "all30": bubbles,
        "clean20": bubbles[bubbles["selected_clean"].astype(bool)],
        "bad10": bubbles[bubbles["in_bad_list"].astype(bool)],
    }

    summary = {}
    weight_frames = []
    for name, subset in cases.items():
        result = _run_case(name, subset, clusters, cfg)
        weight_frames.append(result.pop("weights"))
        summary[name] = result
        print(
            f"{name}: N_b={result['n_bubbles']} N_c={result['n_clusters']} "
            f"E={result['e_ratio']:.3f} (null {result['null']['null_e_mean']:.3f} "
            f"± {result['null']['null_e_std']:.3f}, p={result['null']['null_e_p_value']:.3f}) "
            f"H={result['entropy_bits']:.3f} ({result['entropy_fraction']:.3f} Hmax)"
        )

    weights = pd.concat(weight_frames, ignore_index=True)
    weights.to_csv(config.RESULTS_DIR / "per_bubble_weights.csv", index=False)

    with open(config.RESULTS_DIR / "spatial_stats.json", "w") as handle:
        json.dump(summary, handle, indent=2)

    lines = [
        "# Normalised spatial statistic",
        "",
        "Both the shell and background PDFs are normalised over the same Delta domain.",
        "The background is drawn uniformly from the convex hull of the cluster footprint.",
        "",
        "| case | N bubbles | N clusters | E | null E | p(E) | H (bit) | H/Hmax |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, record in summary.items():
        lines.append(
            f"| {name} | {record['n_bubbles']} | {record['n_clusters']} | "
            f"{record['e_ratio']:.3f} | {record['null']['null_e_mean']:.3f} ± "
            f"{record['null']['null_e_std']:.3f} | {record['null']['null_e_p_value']:.3f} | "
            f"{record['entropy_bits']:.3f} | {record['entropy_fraction']:.3f} |"
        )
    lines.extend(
        [
            "",
            "The 10 rejected bubbles are analysed separately to show how much of the",
            "legacy signal depends on objects the upstream cleaning removed.",
        ]
    )
    (config.RESULTS_DIR / "spatial_stats.md").write_text("\n".join(lines) + "\n")
    print(f"\nWrote {config.RESULTS_DIR / 'spatial_stats.json'}")
    print(f"Wrote {config.RESULTS_DIR / 'spatial_stats.md'}")
    print(f"Wrote {config.RESULTS_DIR / 'per_bubble_weights.csv'}")


if __name__ == "__main__":
    main()
