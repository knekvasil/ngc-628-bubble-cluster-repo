# NGC 628 superbubble / sequential star formation

Official code repository for the paper:

> **Inferring superbubble formation from star cluster dynamics in NGC 628**  
> K. J. Nekvasil, K. Roy, R. Kipper, A. N. Triantafyllaki  
> *Advances in Astronomy and Space Physics* (2026)

This is a code-and-data release. It contains the analysis package, the
processed catalogues, and the scripts needed to reproduce the main Monte Carlo
and spatial-statistic results.

## Contents

| Path | Description |
|---|---|
| `src/sb_review/` | Analysis package: catalogues, kinematics, shell statistics, Monte Carlo |
| `scripts/` | Data assembly, simulation, and validation scripts |
| `data/processed/` | Harmonised bubble and cluster catalogues used in the main analysis |
| `data/legacy/` | Legacy 30-bubble catalogue and the adopted rotation curve |
| `data/external/` | Minimal external inputs used by the main analysis |

## Quick start

```bash
python -m pip install -e .
make all
```

`make all` runs the core analysis from the included processed catalogues.
Outputs are written to `results/` at runtime.

Individual steps can be run separately:

```bash
make bubble
make stats
make stats-full
make arm-bubble
make p1
make ck
make nebula
```

## Data notes

The processed catalogues and the minimal external inputs needed by the core
analysis are included. Rebuilding them from the full raw survey delivery
requires the PHANGS-CAT FITS files; set `SB_REVIEW_ECML` to their location and
run `python scripts/build_datasets.py`.

The repository is limited to the main analysis. It does not include the
neural-network emulator, manuscript sources, publication figures, or unit-test
suite. The core analysis is self-contained without them.

## Citation

If you use this code or the catalogue products, please cite the paper above.
The external survey data should be cited according to their original
publications (LEGUS, PHANGS-HST, PHANGS-JWST, PHANGS-ALMA, PHANGS-MUSE).
