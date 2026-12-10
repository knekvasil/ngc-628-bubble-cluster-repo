#!/usr/bin/env python3
"""Run the normalised spatial statistic on the full cleaned catalogue.

Uses PHANGS-CAT clusters in the tangent-plane frame.  Only bubbles with at
least one cluster in the shell support region are used for the statistic;
bubbles with no cluster carry no information and would only inflate the
entropy by adding zero-weight bins.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sb_review import config  # noqa: E402
from sb_review.stats import (  # noqa: E402
    ShellConfig,
    compute_spatial_stats_streaming,
    eligible_bubble_mask,
    permutation_null_streaming,
)


def _run_case(name: str, bubbles: pd.DataFrame, clusters: pd.DataFrame, cfg: ShellConfig) -> dict:
    mask = eligible_bubble_mask(bubbles, clusters, cfg=cfg)
    eligible = bubbles[mask].reset_index(drop=True)
    start = time.time()
    result = compute_spatial_stats_streaming(
        eligible,
        clusters,
        prior=0.5,
        cfg=cfg,
        rng=None,
    )
    null = permutation_null_streaming(
        eligible,
        clusters,
        prior=0.5,
        n_iterations=30,
        cfg=cfg,
        seed=42,
    )
    return {
        "case": name,
        "n_bubbles_total": int(len(bubbles)),
        "n_bubbles_eligible": int(len(eligible)),
        "n_clusters": int(len(clusters)),
        "e_ratio": result["e_ratio"],
        "entropy_bits": result["entropy_bits"],
        "entropy_max_bits": result["entropy_max_bits"],
        "entropy_fraction": result["entropy_fraction"],
        "null": null,
        "elapsed_sec": time.time() - start,
        "weights": pd.DataFrame(
            {
                "bubble_id": eligible["bubble_id"].to_numpy(),
                "radius_pc": eligible["radius_pc"].to_numpy(),
                "weight": result["bubble_weights"],
                "fraction": result["normalized_weights"],
            }
        ),
    }


def main() -> None:
    config.ensure_output_dirs()
    cfg = ShellConfig(n_random=5000, n_grid=1201)
    bubbles = pd.read_csv(config.DATA_OUT_DIR / "bubbles_full.csv")

    cases = {}
    weight_frames = []
    for name, path in [
        ("machine", config.DATA_OUT_DIR / "clusters_phangs_machine.csv"),
        ("human", config.DATA_OUT_DIR / "clusters_phangs_human.csv"),
    ]:
        clusters = pd.read_csv(path)
        clusters = clusters[(clusters["age_myr"] > 0) & (clusters["age_myr"] <= 300)].reset_index(drop=True)
        record = _run_case(name, bubbles, clusters, cfg)
        weight_frames.append(record.pop("weights").assign(case=name))
        cases[name] = record
        print(
            f"{name}: N_b={record['n_bubbles_eligible']}/{record['n_bubbles_total']} "
            f"N_c={record['n_clusters']} E={record['e_ratio']:.3f} "
            f"(null {record['null']['null_e_mean']:.3f} ± {record['null']['null_e_std']:.3f}, "
            f"p={record['null']['null_e_p_value']:.3f}) "
            f"H={record['entropy_bits']:.3f} ({record['entropy_fraction']:.3f} Hmax) "
            f"[{record['elapsed_sec']:.1f}s]"
        )

    pd.concat(weight_frames, ignore_index=True).to_csv(
        config.RESULTS_DIR / "per_bubble_weights_full.csv", index=False
    )
    with open(config.RESULTS_DIR / "spatial_full.json", "w") as handle:
        json.dump(cases, handle, indent=2)

    lines = [
        "# Full-catalogue normalised spatial statistic",
        "",
        "Only bubbles with at least one cluster in the shell support region are used.",
        "The cluster prior is 0.5 (uninformative), so E is a mixture likelihood ratio,",
        "not the legacy classification-confidence-weighted ratio.",
        "",
        "| catalogue | N bubbles | N clusters | E | null E | p(E) | H/Hmax |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, record in cases.items():
        lines.append(
            f"| {name} | {record['n_bubbles_eligible']} / {record['n_bubbles_total']} | "
            f"{record['n_clusters']} | {record['e_ratio']:.3f} | "
            f"{record['null']['null_e_mean']:.3f} ± {record['null']['null_e_std']:.3f} | "
            f"{record['null']['null_e_p_value']:.3f} | {record['entropy_fraction']:.3f} |"
        )
    (config.RESULTS_DIR / "spatial_full.md").write_text("\n".join(lines) + "\n")
    print(f"\nWrote {config.RESULTS_DIR / 'spatial_full.json'}")
    print(f"Wrote {config.RESULTS_DIR / 'spatial_full.md'}")
    print(f"Wrote {config.RESULTS_DIR / 'per_bubble_weights_full.csv'}")


if __name__ == "__main__":
    main()
