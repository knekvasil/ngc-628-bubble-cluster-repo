#!/usr/bin/env python3
"""Reproduce the shell-width / softness sensitivity of the legacy statistic.

The manuscript quotes a range of normalized E over a 3 x 3 grid of shell
half-widths (0.2R, 0.3R, 0.4R) and softness fractions (0.1, 0.2, 0.3 of the
half-width).  This script runs exactly that grid on the legacy all-30 and
clean-20 samples and writes the table used in the supplement.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sb_review import config  # noqa: E402
from sb_review.stats import ShellConfig, compute_spatial_stats  # noqa: E402


def main() -> None:
    config.ensure_output_dirs()
    bubbles = pd.read_csv(config.DATA_OUT_DIR / "bubbles_legacy.csv")
    clusters = pd.read_csv(config.DATA_OUT_DIR / "clusters_legacy.csv")
    cases = {
        "all30": bubbles,
        "clean20": bubbles[bubbles["selected_clean"].astype(bool)],
    }

    rows = []
    for width in (0.2, 0.3, 0.4):
        for softness in (0.1, 0.2, 0.3):
            cfg = ShellConfig(
                width_fraction=width,
                softness_fraction=softness,
                n_random=5000,
                n_grid=1201,
            )
            for name, subset in cases.items():
                result = compute_spatial_stats(subset, clusters, cfg=cfg, rng=None)
                rows.append(
                    {
                        "sample": name,
                        "shell_width_fraction": width,
                        "softness_fraction": softness,
                        "n_bubbles": int(len(subset)),
                        "e_ratio": float(result["e_ratio"]),
                    }
                )
                print(
                    f"{name}: width={width:.1f}R softness={softness:.1f} "
                    f"E={result['e_ratio']:.4f}"
                )

    table = pd.DataFrame(rows)
    table.to_csv(config.RESULTS_DIR / "shell_sensitivity.csv", index=False)

    summary = {}
    for name in cases:
        subset = table[table["sample"] == name]
        at_width = subset[subset["softness_fraction"] == 0.2]
        at_default_width = subset[subset["shell_width_fraction"] == 0.3]
        summary[name] = {
            "e_min": float(subset["e_ratio"].min()),
            "e_max": float(subset["e_ratio"].max()),
            "e_at_default": float(
                at_default_width[at_default_width["softness_fraction"] == 0.2][
                    "e_ratio"
                ].iloc[0]
            ),
            "e_range_fixed_softness_0.2": [
                float(at_width["e_ratio"].min()),
                float(at_width["e_ratio"].max()),
            ],
            "e_range_fixed_width_0.3": [
                float(at_default_width["e_ratio"].min()),
                float(at_default_width["e_ratio"].max()),
            ],
            "max_softness_change_at_fixed_width": float(
                at_default_width["e_ratio"].max()
                - at_default_width["e_ratio"].min()
            ),
        }
    with open(config.RESULTS_DIR / "shell_sensitivity.json", "w") as handle:
        json.dump(summary, handle, indent=2)

    lines = [
        "# Shell-width and softness sensitivity",
        "",
        "Legacy spatial statistic on the all-30 and clean-20 samples.",
        "Both PDFs are normalised over the same Delta domain; the background",
        "uses 5,000 uniform points and a 1,201-point grid, as in the main run.",
        "",
        "| sample | width | softness s/sigma | E |",
        "|---|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['sample']} | {row['shell_width_fraction']:.1f}R | "
            f"{row['softness_fraction']:.1f} | {row['e_ratio']:.4f} |"
        )
    lines.extend(
        [
            "",
            "The ranges quoted in the manuscript are over the full 3x3 grid.",
            f"all30: {summary['all30']['e_min']:.3f}-{summary['all30']['e_max']:.3f}; "
            f"clean20: {summary['clean20']['e_min']:.3f}-{summary['clean20']['e_max']:.3f}.",
            "The largest softness change at fixed width 0.3R is "
            f"{max(summary['all30']['max_softness_change_at_fixed_width'], summary['clean20']['max_softness_change_at_fixed_width']):.3f}.",
        ]
    )
    (config.RESULTS_DIR / "shell_sensitivity.md").write_text("\n".join(lines) + "\n")
    print(f"\nWrote {config.RESULTS_DIR / 'shell_sensitivity.csv'}")
    print(f"Wrote {config.RESULTS_DIR / 'shell_sensitivity.json'}")
    print(f"Wrote {config.RESULTS_DIR / 'shell_sensitivity.md'}")


if __name__ == "__main__":
    main()
