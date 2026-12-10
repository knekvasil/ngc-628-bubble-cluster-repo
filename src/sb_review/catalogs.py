"""Catalogue loading, cross-matching, and audit helpers.

The goal is to make the data decisions explicit and reproducible:

- legacy c_b sample: 30 bubbles / 1471 clusters, tied to raw annotator A;
- full cleaned PHANGS-JWST bubble catalogue: 2702 bubbles;
- PHANGS-CAT DR5 clusters for NGC 628, human and machine class 1+2.

All positions in the new products are projected to a tangent plane in pc.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from . import config

# ---------------------------------------------------------------------------
# RA/Dec parsing
# ---------------------------------------------------------------------------

_DMS_RE = re.compile(r"^\s*([+-]?)(\d+)d(\d+)m([\d.]+)s\s*$")


def parse_dms(value: str, *, is_ra: bool = False) -> float:
    """Parse strings such as ``24d08m55.9s`` or ``+15d48m7.9s`` to degrees."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return float("nan")
    text = str(value).strip()
    match = _DMS_RE.match(text)
    if match is None:
        # Some catalogues use a space-separated or colon-separated form.
        text = text.replace(":", " ").replace("h", " ").replace("d", " ").replace("m", " ").replace("s", " ")
        parts = text.split()
        if len(parts) != 3:
            raise ValueError(f"Cannot parse coordinate: {value!r}")
        sign = -1.0 if parts[0].startswith("-") else 1.0
        deg = abs(float(parts[0]))
        minute = float(parts[1])
        second = float(parts[2])
        return sign * (deg + minute / 60.0 + second / 3600.0)
    sign = -1.0 if match.group(1) == "-" else 1.0
    deg = float(match.group(2))
    minute = float(match.group(3))
    second = float(match.group(4))
    return sign * (deg + minute / 60.0 + second / 3600.0)


def project_to_pc(
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
    *,
    ra0: float = config.RA_CENTRE_DEG,
    dec0: float = config.DEC_CENTRE_DEG,
    pc_per_arcsec: float = config.PC_PER_ARCSEC,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Small-angle tangent-plane projection around the galaxy centre.

    NGC 628 is ~9 deg inclination and the catalogue footprint is << 1 deg,
    so the small-angle approximation is adequate for this analysis.
    """
    ra = np.asarray(ra_deg, dtype=float)
    dec = np.asarray(dec_deg, dtype=float)
    x_pc = (ra - ra0) * np.cos(np.deg2rad(dec0)) * 3600.0 * pc_per_arcsec
    y_pc = (dec - dec0) * 3600.0 * pc_per_arcsec
    r_pc = np.hypot(x_pc, y_pc)
    return x_pc, y_pc, r_pc


# ---------------------------------------------------------------------------
# Bubble catalogues
# ---------------------------------------------------------------------------

def load_bad_bubble_ids(path: Path = config.BAD_BUBBLE_LIST) -> set[int]:
    if not path.exists():
        return set()
    frame = pd.read_csv(path)
    column = frame.columns[0]
    return {int(v) for v in frame[column].dropna().astype(int)}


def load_raw_annotator_a(path: Path = config.RAW_A_CATALOGUE) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["ID"] = frame["ID"].astype(int)
    frame["ra_deg"] = frame["RA_DMS"].map(parse_dms)
    frame["dec_deg"] = frame["DEC_DMS"].map(parse_dms)
    frame["radius_pc"] = frame["AVG_RAD_PC"].astype(float)
    return frame


def load_cleaned_bubbles(path: Path = config.CLEANED_BUBBLE_CATALOGUE) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["bubble_id"] = frame["GLOBAL_ID"].astype(int)
    frame["ra_deg"] = frame["RA_DMS"].map(parse_dms)
    frame["dec_deg"] = frame["DEC_DMS"].map(parse_dms)
    frame["radius_pc"] = frame["AVG_RAD_PC"].astype(float)
    frame["in_bad_list"] = frame["bubble_id"].isin(load_bad_bubble_ids())
    frame["selected_clean"] = ~frame["in_bad_list"]
    frame["catalogue"] = frame["CATALOGUE"].astype(str)
    frame["size_class"] = frame["SIZE_CLASS"].astype(str)
    frame["x_pc"], frame["y_pc"], frame["r_gal_pc"] = project_to_pc(
        frame["ra_deg"].to_numpy(), frame["dec_deg"].to_numpy()
    )
    return frame


def load_legacy_bubbles(path: Path = config.LEGACY_CB_CSV) -> pd.DataFrame:
    frame = pd.read_csv(path)
    bubbles = frame[frame["color"] == "blue"].copy()
    bubbles["bubble_id"] = bubbles["ID_str"].astype(int)
    bubbles["radius_pc"] = bubbles["radius"].astype(float) * config.LEGACY_BUBBLE_PC_PER_UNIT
    bubbles["x_pc"] = (bubbles["x"].astype(float) - config.LEGACY_CENTRE_X) * config.LEGACY_BUBBLE_PC_PER_UNIT
    bubbles["y_pc"] = (bubbles["y"].astype(float) - config.LEGACY_CENTRE_Y) * config.LEGACY_BUBBLE_PC_PER_UNIT
    bubbles["r_gal_pc"] = np.hypot(bubbles["x_pc"], bubbles["y_pc"])

    raw_a = load_raw_annotator_a()
    raw_a = raw_a.rename(columns={"ID": "bubble_id", "AVG_RAD_PC": "raw_a_radius_pc"})
    bubbles = bubbles.merge(
        raw_a[["bubble_id", "raw_a_radius_pc", "ra_deg", "dec_deg"]],
        on="bubble_id",
        how="left",
    )
    cleaned_ids = set(load_cleaned_bubbles()["bubble_id"])
    bad_ids = load_bad_bubble_ids()
    bubbles["in_raw_A"] = bubbles["raw_a_radius_pc"].notna()
    bubbles["in_cleaned"] = bubbles["bubble_id"].isin(cleaned_ids)
    bubbles["in_bad_list"] = bubbles["bubble_id"].isin(bad_ids)
    bubbles["selected_clean"] = bubbles["in_cleaned"] & ~bubbles["in_bad_list"]
    bubbles["catalogue"] = "A"
    bubbles["size_class"] = np.where(bubbles["in_bad_list"], "rejected", "legacy_selected")
    # Keep the empirical scale ratio for auditing.
    bubbles["scale_ratio_pc_per_unit"] = bubbles["raw_a_radius_pc"] / bubbles["radius"].astype(float)
    return bubbles


# ---------------------------------------------------------------------------
# Cluster catalogues
# ---------------------------------------------------------------------------

def load_legacy_clusters(path: Path = config.LEGACY_CB_CSV) -> pd.DataFrame:
    frame = pd.read_csv(path)
    clusters = frame[frame["color"] == "red"].copy()
    clusters["cluster_id"] = [f"legacy_{i:05d}" for i in range(len(clusters))]
    # ``P_value`` is a column distributed with the legacy ``c_b_reg_cleaned.csv``
    # file and used exactly as the association prior in the original ``sp3.py``.
    # It is not a LEGUS catalogue column; the catalogue repository does not
    # document its derivation.  The manuscript therefore calls it the
    # "legacy-catalogue association probability", not a LEGUS classification
    # confidence.
    clusters["p_cl"] = clusters["P_value"].fillna(0.0).astype(float)
    clusters["x_pc"] = (clusters["x"].astype(float) - config.LEGACY_CENTRE_X) * config.LEGACY_BUBBLE_PC_PER_UNIT
    clusters["y_pc"] = (clusters["y"].astype(float) - config.LEGACY_CENTRE_Y) * config.LEGACY_BUBBLE_PC_PER_UNIT
    clusters["r_gal_pc"] = np.hypot(clusters["x_pc"], clusters["y_pc"])
    clusters["age_myr"] = np.nan
    clusters["age_err_myr"] = np.nan
    clusters["age_source"] = "none"
    clusters["mass_msun"] = np.nan
    clusters["catalogue"] = "legacy_c_b"
    return clusters


def _numeric_column(table, name: str) -> np.ndarray:
    if name not in table.colnames:
        return np.full(len(table), np.nan, dtype=float)
    column = table[name]
    try:
        values = np.array(column, dtype=float)
    except (TypeError, ValueError):
        values = np.array([float(v) if str(v) not in ("--", "", "nan") else np.nan for v in column], dtype=float)
    if np.ma.isMaskedArray(values):
        values = np.ma.filled(values, np.nan)
    return values.astype(float)


def load_phangs_clusters(
    fits_path: Path,
    *,
    catalogue_label: str,
) -> pd.DataFrame:
    """Load one PHANGS-CAT DR5 class 1+2 catalogue for NGC 628."""
    try:
        from astropy.table import Table
    except ImportError as exc:  # pragma: no cover - dependency is present in this environment
        raise ImportError("astropy is required to load PHANGS-CAT FITS files") from exc

    table = Table.read(fits_path)
    galaxy = np.array([str(v) for v in table["PHANGS_GALAXY"]])
    mask = np.array(["628" in value for value in galaxy])
    sub = table[mask]
    if len(sub) == 0:
        raise ValueError(f"No NGC 628 rows found in {fits_path}")

    ra = _numeric_column(sub, "PHANGS_RA")
    dec = _numeric_column(sub, "PHANGS_DEC")

    age_thilker = _numeric_column(sub, "PHANGS_DR5_THILKER25_AGE")
    age_thilker_err = _numeric_column(sub, "PHANGS_DR5_THILKER25_AGE_ERR")
    mass_thilker = _numeric_column(sub, "PHANGS_DR5_THILKER25_MASS")
    mass_thilker_err = _numeric_column(sub, "PHANGS_DR5_THILKER25_MASS_ERR")

    age_turner = _numeric_column(sub, "PHANGS_DR3_TURNER21_AGE")
    age_turner_err = _numeric_column(sub, "PHANGS_DR3_TURNER21_AGE_ERR")
    mass_turner = _numeric_column(sub, "PHANGS_DR3_TURNER21_MASS")
    mass_turner_err = _numeric_column(sub, "PHANGS_DR3_TURNER21_MASS_ERR")

    use_thilker = np.isfinite(age_thilker) & (age_thilker > 0)
    age = np.where(use_thilker, age_thilker, age_turner)
    age_err = np.where(use_thilker, age_thilker_err, age_turner_err)
    mass = np.where(use_thilker, mass_thilker, mass_turner)
    mass_err = np.where(use_thilker, mass_thilker_err, mass_turner_err)
    age_source = np.where(use_thilker, "Thilker25", "Turner21")

    # Replace missing/zero errors with a conservative 25 per cent.
    age_err = np.where(np.isfinite(age_err) & (age_err > 0), age_err, 0.25 * age)
    mass_err = np.where(np.isfinite(mass_err) & (mass_err > 0), mass_err, 0.25 * mass)

    frame = pd.DataFrame(
        {
            "cluster_id": [f"{catalogue_label}_{i:05d}" for i in range(len(sub))],
            "ra_deg": ra,
            "dec_deg": dec,
            "age_myr": age,
            "age_err_myr": age_err,
            "age_source": age_source,
            "mass_msun": mass,
            "mass_err_msun": mass_err,
            "class_human": _numeric_column(sub, "PHANGS_CLUSTER_CLASS_HUMAN"),
            "class_ml": _numeric_column(sub, "PHANGS_CLUSTER_CLASS_ML_VGG"),
            "phangs_id": _numeric_column(sub, "ID_PHANGS_CLUSTER"),
            "catalogue": catalogue_label,
        }
    )
    frame = frame[np.isfinite(frame["age_myr"]) & (frame["age_myr"] > 0)].reset_index(drop=True)
    frame["x_pc"], frame["y_pc"], frame["r_gal_pc"] = project_to_pc(
        frame["ra_deg"].to_numpy(), frame["dec_deg"].to_numpy()
    )
    return frame


# ---------------------------------------------------------------------------
# Build all products
# ---------------------------------------------------------------------------

def _bubble_stats(frame: pd.DataFrame) -> dict:
    radii = frame["radius_pc"].to_numpy(dtype=float)
    return {
        "n": int(len(frame)),
        "radius_pc_min": float(np.nanmin(radii)) if len(radii) else None,
        "radius_pc_median": float(np.nanmedian(radii)) if len(radii) else None,
        "radius_pc_max": float(np.nanmax(radii)) if len(radii) else None,
    }


def build_all() -> dict:
    """Load all catalogues, write harmonised products, and return the audit."""
    config.ensure_output_dirs()

    cleaned = load_cleaned_bubbles()
    legacy_bubbles = load_legacy_bubbles()
    legacy_clusters = load_legacy_clusters()
    human = load_phangs_clusters(config.PHANGS_HUMAN_FITS, catalogue_label="phangs_human")
    machine = load_phangs_clusters(config.PHANGS_MACHINE_FITS, catalogue_label="phangs_machine")

    cleaned.to_csv(config.DATA_OUT_DIR / "bubbles_full.csv", index=False)
    legacy_bubbles.to_csv(config.DATA_OUT_DIR / "bubbles_legacy.csv", index=False)
    legacy_clusters.to_csv(config.DATA_OUT_DIR / "clusters_legacy.csv", index=False)
    human.to_csv(config.DATA_OUT_DIR / "clusters_phangs_human.csv", index=False)
    machine.to_csv(config.DATA_OUT_DIR / "clusters_phangs_machine.csv", index=False)

    bad_ids = load_bad_bubble_ids()
    legacy_ids = set(legacy_bubbles["bubble_id"].astype(int))
    legacy_bad = sorted(legacy_ids & bad_ids)
    legacy_clean = sorted(legacy_ids - bad_ids)
    raw_a_ids = set(load_raw_annotator_a()["ID"].astype(int))

    audit = {
        "adopted": {
            "distance_mpc": config.DISTANCE_MPC,
            "pc_per_arcsec": config.PC_PER_ARCSEC,
            "ra_centre_deg": config.RA_CENTRE_DEG,
            "dec_centre_deg": config.DEC_CENTRE_DEG,
            "legacy_bubble_pc_per_unit": config.LEGACY_BUBBLE_PC_PER_UNIT,
            "legacy_cluster_pc_per_pixel": config.LEGACY_CLUSTER_PC_PER_PIXEL,
        },
        "full_cleaned_bubbles": _bubble_stats(cleaned),
        "legacy_bubbles": {
            **_bubble_stats(legacy_bubbles),
            "n_in_raw_A": int(legacy_bubbles["in_raw_A"].sum()),
            "n_in_cleaned": int(legacy_bubbles["in_cleaned"].sum()),
            "n_on_bad_list": int(legacy_bubbles["in_bad_list"].sum()),
            "n_clean": int(legacy_bubbles["selected_clean"].sum()),
            "bad_ids": legacy_bad,
            "clean_ids": legacy_clean,
            "all_from_raw_A": bool(legacy_ids.issubset(raw_a_ids)),
            "scale_ratio_unique": sorted({round(float(v), 9) for v in legacy_bubbles["scale_ratio_pc_per_unit"].dropna()}),
        },
        "clusters": {
            "legacy_c_b": int(len(legacy_clusters)),
            "phangs_human": int(len(human)),
            "phangs_machine": int(len(machine)),
            "legacy_age_coverage": "none (no per-cluster ages in c_b)",
            "phangs_human_age_median_myr": float(human["age_myr"].median()),
            "phangs_machine_age_median_myr": float(machine["age_myr"].median()),
        },
        "notes": [
            "The legacy 30-bubble sample is not the cleaned PHANGS-JWST catalogue.",
            "10 of the 30 legacy bubbles are on badBubbles.txt; only 20 are clean.",
            "Legacy bubble radii use 5.270328 pc per catalogue unit; the old simulation used 2.220981 pc/px.",
        ],
    }

    with open(config.DATA_OUT_DIR / "audit_summary.json", "w") as handle:
        json.dump(audit, handle, indent=2)

    _write_audit_markdown(audit, config.DATA_OUT_DIR / "audit_summary.md")
    return audit


def _write_audit_markdown(audit: dict, path: Path) -> None:
    lines = [
        "# Data audit",
        "",
        "Generated by `scripts/build_datasets.py`.",
        "",
        "## Adopted frame",
        "",
        f"- Distance: {audit['adopted']['distance_mpc']} Mpc",
        f"- Scale: {audit['adopted']['pc_per_arcsec']} pc/arcsec",
        f"- Centre: RA {audit['adopted']['ra_centre_deg']}, Dec {audit['adopted']['dec_centre_deg']}",
        f"- Legacy bubble scale: {audit['adopted']['legacy_bubble_pc_per_unit']} pc per catalogue unit",
        f"- Legacy cluster scale: {audit['adopted']['legacy_cluster_pc_per_pixel']} pc/px",
        "",
        "## Full cleaned bubble catalogue",
        "",
        f"- N = {audit['full_cleaned_bubbles']['n']}",
        f"- Radius: {audit['full_cleaned_bubbles']['radius_pc_min']:.1f} – "
        f"{audit['full_cleaned_bubbles']['radius_pc_max']:.1f} pc "
        f"(median {audit['full_cleaned_bubbles']['radius_pc_median']:.1f} pc)",
        "",
        "## Legacy 30-bubble sample",
        "",
        f"- N = {audit['legacy_bubbles']['n']}",
        f"- Radius: {audit['legacy_bubbles']['radius_pc_min']:.1f} – "
        f"{audit['legacy_bubbles']['radius_pc_max']:.1f} pc "
        f"(median {audit['legacy_bubbles']['radius_pc_median']:.1f} pc)",
        f"- All from raw annotator A: {audit['legacy_bubbles']['all_from_raw_A']}",
        f"- In cleaned catalogue: {audit['legacy_bubbles']['n_in_cleaned']}",
        f"- On badBubbles list: {audit['legacy_bubbles']['n_on_bad_list']}",
        f"- Clean subset: {audit['legacy_bubbles']['n_clean']}",
        f"- Bad IDs: {audit['legacy_bubbles']['bad_ids']}",
        f"- Scale ratio(s): {audit['legacy_bubbles']['scale_ratio_unique']}",
        "",
        "## Clusters",
        "",
        f"- Legacy c_b: {audit['clusters']['legacy_c_b']}",
        f"- PHANGS-CAT human class 1+2: {audit['clusters']['phangs_human']}",
        f"- PHANGS-CAT machine class 1+2: {audit['clusters']['phangs_machine']}",
        f"- PHANGS human median age: {audit['clusters']['phangs_human_age_median_myr']:.1f} Myr",
        f"- PHANGS machine median age: {audit['clusters']['phangs_machine_age_median_myr']:.1f} Myr",
        "",
        "## Notes",
        "",
    ]
    lines.extend(f"- {note}" for note in audit["notes"])
    path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":  # pragma: no cover
    result = build_all()
    print(json.dumps(result, indent=2))
