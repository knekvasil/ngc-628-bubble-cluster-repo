#!/usr/bin/env python3
"""Crossmatch the Ck+2026 supplementary bubble tables to our cleaned catalogue.

Table S1: 104 bubble geometries.
Table S2: 30 big-bubble star-formation histories (t0, t25, t50, t75, mass, Nstars).

This does not add eYSC positions.  It adds independent bubble ages and masses
that can validate the age window and the distance/radius scale.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sb_review import config  # noqa: E402
from sb_review.catalogs import parse_dms, project_to_pc  # noqa: E402

SUPP = config.ECML_DIR / "ck2026"


def parse_ra_hms(value: str) -> float:
    """Parse Ck Table S1 RA in hhmmss to degrees."""
    match = re.match(r"^\s*(\d+)h(\d+)m([\d.]+)s\s*$", str(value))
    if match is None:
        return parse_dms(value)
    hours = float(match.group(1)) + float(match.group(2)) / 60.0 + float(match.group(3)) / 3600.0
    return hours * 15.0


def load_s1() -> pd.DataFrame:
    frame = pd.read_csv(SUPP / "TableS1.dat", sep=r"\s+")
    frame = frame.rename(
        columns={
            "Bubble ID": "ck_id",
            "ra": "ra_dms",
            "dec": "dec_dms",
            "a": "semi_major_arcsec",
            "e": "axis_ratio",
            "PA": "pa_deg",
            "R_B": "ck_radius_pc",
            "d_GC": "ck_gal_r_kpc",
        }
    )
    frame["ra_deg"] = frame["ra_dms"].map(parse_ra_hms)
    frame["dec_deg"] = frame["dec_dms"].map(parse_dms)
    frame["x_pc"], frame["y_pc"], frame["r_gal_pc"] = project_to_pc(
        frame["ra_deg"].to_numpy(), frame["dec_deg"].to_numpy()
    )
    return frame


def load_s2() -> pd.DataFrame:
    frame = pd.read_csv(SUPP / "TableS2.dat", sep=r"\s+")
    frame = frame.rename(
        columns={
            "Bubble ID": "ck_id",
            "N_total": "n_stars_total",
            "t0": "t0_logyr",
            "t25": "t25_logyr",
            "t50": "t50_logyr",
            "t75": "t75_logyr",
            "Mstar": "mstar_log_msun",
            "Mstar_hi": "mstar_hi_log_msun",
            "Mstar_lo": "mstar_lo_log_msun",
        }
    )
    # Ck's t0/t25/t50/t75 are log10(age / yr); convert to Myr.
    for col in ["t0", "t25", "t50", "t75"]:
        frame[f"{col}_myr"] = 10.0 ** frame[f"{col}_logyr"] / 1e6
    keep = [
        "ck_id",
        "n_stars_total",
        "t0_myr",
        "t25_myr",
        "t50_myr",
        "t75_myr",
        "mstar_log_msun",
        "mstar_hi_log_msun",
        "mstar_lo_log_msun",
    ]
    return frame[keep]


def main() -> None:
    config.ensure_output_dirs()
    s1 = load_s1()
    s2 = load_s2()
    ck = s1.merge(s2, on="ck_id", how="left")

    ours = pd.read_csv(config.DATA_OUT_DIR / "bubbles_full.csv")
    tree = cKDTree(ours[["x_pc", "y_pc"]].to_numpy(dtype=float))
    distances, indices = tree.query(ck[["x_pc", "y_pc"]].to_numpy(dtype=float), k=1)
    matched = ours.iloc[indices].reset_index(drop=True)
    ck["match_sep_pc"] = distances
    ck["match_sep_arcsec"] = distances / config.PC_PER_ARCSEC
    ck["our_bubble_id"] = matched["bubble_id"].to_numpy()
    ck["our_radius_pc"] = matched["radius_pc"].to_numpy()
    ck["our_ra_deg"] = matched["ra_deg"].to_numpy()
    ck["our_dec_deg"] = matched["dec_deg"].to_numpy()
    ck["radius_ratio_our_over_ck"] = ck["our_radius_pc"] / ck["ck_radius_pc"]

    # Keep all rows, but define a conservative match for statistics.
    ck["matched"] = (ck["match_sep_arcsec"] < 2.0) & (ck["radius_ratio_our_over_ck"].between(0.8, 1.4))
    ck.to_csv(config.DATA_OUT_DIR / "ck2026_bubbles.csv", index=False)

    good = ck[ck["matched"]]
    s2_good = good[good["t25_myr"].notna()]
    summary = {
        "n_ck_bubbles": int(len(ck)),
        "n_matched_to_our_catalogue": int(len(good)),
        "n_ck_with_sfh": int(ck["t25_myr"].notna().sum()),
        "n_matched_with_sfh": int(len(s2_good)),
        "match_sep_arcsec_median": float(good["match_sep_arcsec"].median()) if len(good) else None,
        "match_sep_arcsec_p90": float(good["match_sep_arcsec"].quantile(0.9)) if len(good) else None,
        "radius_ratio_median": float(good["radius_ratio_our_over_ck"].median()) if len(good) else None,
        "radius_ratio_p16_p84": [
            float(good["radius_ratio_our_over_ck"].quantile(0.16)) if len(good) else None,
            float(good["radius_ratio_our_over_ck"].quantile(0.84)) if len(good) else None,
        ],
        "t25_median_myr": float(s2_good["t25_myr"].median()) if len(s2_good) else None,
        "t25_p16_p84_myr": [
            float(s2_good["t25_myr"].quantile(0.16)) if len(s2_good) else None,
            float(s2_good["t25_myr"].quantile(0.84)) if len(s2_good) else None,
        ],
        "t25_range_myr": [
            float(s2_good["t25_myr"].min()) if len(s2_good) else None,
            float(s2_good["t25_myr"].max()) if len(s2_good) else None,
        ],
        "mstar_median_log_msun": float(s2_good["mstar_log_msun"].median()) if len(s2_good) else None,
        "expected_radius_ratio_for_distance": 9.84 / 9.16,
    }
    with open(config.RESULTS_DIR / "ck2026_crossmatch.json", "w") as handle:
        json.dump(summary, handle, indent=2)

    lines = [
        "# Ck+2026 supplementary-data crossmatch",
        "",
        "Source: `data/external/ck2026/TableS1.dat` and `TableS2.dat`.",
        "",
        f"- Ck bubbles: {summary['n_ck_bubbles']}",
        f"- Matched to our cleaned catalogue (<2 arcsec, radius ratio 0.8–1.4): {summary['n_matched_to_our_catalogue']}",
        f"- Median separation: {summary['match_sep_arcsec_median']:.3f} arcsec",
        f"- Median radius ratio (ours/Ck): {summary['radius_ratio_median']:.3f}",
        f"- Expected ratio for 9.84/9.16 Mpc: {summary['expected_radius_ratio_for_distance']:.3f}",
        f"- Ck bubbles with SFH: {summary['n_ck_with_sfh']}; matched with SFH: {summary['n_matched_with_sfh']}",
        f"- Median t25: {summary['t25_median_myr']:.1f} Myr (16–84%: "
        f"{summary['t25_p16_p84_myr'][0]:.1f}–{summary['t25_p16_p84_myr'][1]:.1f})",
        f"- t25 range: {summary['t25_range_myr'][0]:.1f}–{summary['t25_range_myr'][1]:.1f} Myr",
        f"- Median log Mstar: {summary['mstar_median_log_msun']:.2f}",
        "",
        "This is bubble-age and mass validation only; it does not add eYSC positions.",
    ]
    (config.RESULTS_DIR / "ck2026_crossmatch.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"Wrote {config.DATA_OUT_DIR / 'ck2026_bubbles.csv'}")
    print(f"Wrote {config.RESULTS_DIR / 'ck2026_crossmatch.json'}")


if __name__ == "__main__":
    main()
