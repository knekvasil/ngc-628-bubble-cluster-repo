"""Configuration and path resolution for the revision pipeline.

All paths are resolved from this file so the code can be run from any
directory.  The original paper materials are treated as read-only.
"""

from __future__ import annotations

import os
from pathlib import Path

# src/sb_review/config.py -> parents[2] = repository root
UPDATED_DIR: Path = Path(__file__).resolve().parents[2]
PROJECT_DIR: Path = UPDATED_DIR
ORIGINAL_DIR: Path = UPDATED_DIR / "data" / "legacy"

# Raw external catalogues are not redistributed with this repository.  Set
# SB_REVIEW_ECML to a local copy of the ECML/PHANGS data delivery if you need
# to rebuild the processed catalogues.  The processed catalogues used by the
# main analysis are included under data/processed/.
ECML_DIR: Path = Path(os.environ.get("SB_REVIEW_ECML", UPDATED_DIR / "data" / "external")).resolve()

# ---------------------------------------------------------------------------
# Physical constants / adopted values
# ---------------------------------------------------------------------------
# NGC 628 distance.  The paper uses ~9.8 Mpc; Ck+2026 adopt 9.16 Mpc;
# Mayya+2023 use 9.77 Mpc; Barnes+2023 / Elmegreen+2026 use 9.84 Mpc.
DISTANCE_MPC: float = 9.84
PC_PER_ARCSEC: float = 47.7  # at 9.84 Mpc

# Galaxy centre (J2000).  NGC 628 = M74.
RA_CENTRE_DEG: float = 24.17404
DEC_CENTRE_DEG: float = 15.78347

# Legacy c_b frame: 30-bubble sample.
# Verified empirically: AVG_RAD_PC / c_b_radius = 5.270328356323889.
LEGACY_BUBBLE_PC_PER_UNIT: float = 5.270328356323889
LEGACY_CLUSTER_PC_PER_PIXEL: float = 2.220981142620127  # from original m3.py
LEGACY_CENTRE_X: float = 1346.065259771722
LEGACY_CENTRE_Y: float = 564.5894306413513

# Conversion: 1 km/s = 1.022712 pc/Myr.
KM_S_TO_PC_PER_MYR: float = 1.022712165

# ---------------------------------------------------------------------------
# Input paths
# ---------------------------------------------------------------------------
LEGACY_DATA_DIR: Path = UPDATED_DIR / "data" / "legacy"
LEGACY_CB_CSV: Path = LEGACY_DATA_DIR / "c_b_reg_cleaned.csv"
LEGACY_CLUSTER_MOVEMENT_CSV: Path = LEGACY_DATA_DIR / "cluster_movement.csv"
LEGACY_ROTATION_CURVE: Path = LEGACY_DATA_DIR / "628_rotcurv_Aniyan18.txt"

RAW_CATALOGUE_DIR: Path = ECML_DIR / "bubbleDetection" / "data" / "raw" / "catalogue"
PROCESSED_CATALOGUE_DIR: Path = ECML_DIR / "bubbleDetection" / "data" / "processed" / "metadata"
CLEANED_BUBBLE_CATALOGUE: Path = PROCESSED_CATALOGUE_DIR / "cleanedSegregatedMergedCatalogue.txt"
BAD_BUBBLE_LIST: Path = PROCESSED_CATALOGUE_DIR / "badBubbles.txt"
RAW_A_CATALOGUE: Path = RAW_CATALOGUE_DIR / "jwst_bubble_properties_A.txt"

PHANGS_CAT_DIR: Path = ECML_DIR / "phangs_cat"
PHANGS_HUMAN_FITS: Path = (
    PHANGS_CAT_DIR / "hlsp_phangs-cat_hst_acs-uvis_dr5-targets_v1_human-class1+2-primary.fits"
)
PHANGS_MACHINE_FITS: Path = (
    PHANGS_CAT_DIR / "hlsp_phangs-cat_hst_acs-uvis_dr5-targets_v1_machine-class1+2-primary.fits"
)


# ---------------------------------------------------------------------------
# Output paths
# ---------------------------------------------------------------------------
DATA_OUT_DIR: Path = UPDATED_DIR / "data" / "processed"
RESULTS_DIR: Path = UPDATED_DIR / "results"
LOGS_DIR: Path = UPDATED_DIR / "logs"


def ensure_output_dirs() -> None:
    """Create output directories if they do not exist."""
    for path in (DATA_OUT_DIR, RESULTS_DIR, LOGS_DIR):
        path.mkdir(parents=True, exist_ok=True)
