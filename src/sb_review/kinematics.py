"""Circular-orbit kinematics for the NGC 628 revision.

Conventions
-----------
- Lookback time ``t`` in Myr: ``t = 0`` is today, positive values are in the past.
- A cluster observed today with age ``b`` was born at lookback ``b``.
- The present-day position is the catalogue position.
- Position at lookback ``t`` is the present position rotated by ``-omega * t``.
  At ``t = 0`` this is the present position; at ``t = b`` it is the birth
  position.  This is a backward integration from today to birth.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.ndimage import median_filter

from . import config

# Aniyan et al. (2018) tabulate the rotation curve at their adopted
# distance of 8.6 Mpc.  The rest of this analysis adopts 9.84 Mpc, so the
# tabulated radii must be rescaled before interpolation; the velocities
# themselves are distance-independent.
ANIYAN_DISTANCE_MPC = 8.6


@dataclass
class RotationCurve:
    r_kpc: np.ndarray
    vrot_kms: np.ndarray
    smooth_window: int = 101

    def __post_init__(self) -> None:
        order = np.argsort(self.r_kpc)
        r = np.asarray(self.r_kpc, dtype=float)[order]
        v = np.asarray(self.vrot_kms, dtype=float)[order]
        if len(v) >= self.smooth_window:
            v = median_filter(v, size=self.smooth_window)
        self._interp = interp1d(
            r,
            v,
            kind="linear",
            bounds_error=False,
            fill_value=(v[0], v[-1]),
        )

    def vrot(self, r_kpc: np.ndarray | float) -> np.ndarray:
        return self._interp(np.asarray(r_kpc, dtype=float))

    def omega(self, x_pc: np.ndarray, y_pc: np.ndarray, *, rotation_sign: float = -1.0) -> np.ndarray:
        """Angular velocity in rad/Myr at projected position(s), pc."""
        x = np.asarray(x_pc, dtype=float)
        y = np.asarray(y_pc, dtype=float)
        r_pc = np.hypot(x, y)
        r_kpc = r_pc / 1000.0
        vrot_kms = self.vrot(r_kpc)
        vrot_pc_myr = vrot_kms * config.KM_S_TO_PC_PER_MYR
        with np.errstate(divide="ignore", invalid="ignore"):
            omega = np.divide(
                rotation_sign * vrot_pc_myr,
                r_pc,
                out=np.zeros_like(r_pc, dtype=float),
                where=r_pc > 0,
            )
        return omega


def load_rotation_curve(path: Path = config.LEGACY_ROTATION_CURVE) -> RotationCurve:
    frame = pd.read_csv(path, sep=r"\s+")
    if "R" not in frame.columns or "vrot" not in frame.columns:
        raise ValueError(f"Rotation curve must contain R and vrot columns: {path}")
    frame = frame[frame["R"] >= 0.5].copy()
    frame = frame.sort_values("R")
    # Rescale the tabulated radii from Aniyan's 8.6 Mpc to the adopted
    # distance.  Without this, the angular velocity is evaluated at the
    # wrong physical radius for every cluster.
    radius_scale = config.DISTANCE_MPC / ANIYAN_DISTANCE_MPC
    return RotationCurve(
        r_kpc=frame["R"].to_numpy(dtype=float) * radius_scale,
        vrot_kms=frame["vrot"].to_numpy(dtype=float),
    )


def rotate(x: np.ndarray | float, y: np.ndarray | float, theta: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    """Rotate about the origin by ``theta`` radians."""
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    theta_arr = np.asarray(theta, dtype=float)
    cos_t = np.cos(theta_arr)
    sin_t = np.sin(theta_arr)
    return x_arr * cos_t - y_arr * sin_t, x_arr * sin_t + y_arr * cos_t


def position_at_lookback(
    x_present: np.ndarray | float,
    y_present: np.ndarray | float,
    omega: np.ndarray | float,
    lookback_myr: np.ndarray | float,
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate a present-day position backward by ``omega * lookback``."""
    theta = -np.asarray(omega, dtype=float) * np.asarray(lookback_myr, dtype=float)
    return rotate(x_present, y_present, theta)


def position_at_age(
    x_present: np.ndarray | float,
    y_present: np.ndarray | float,
    omega: np.ndarray | float,
    age_myr: np.ndarray | float,
) -> tuple[np.ndarray, np.ndarray]:
    """Alias for the birth position (lookback = age)."""
    return position_at_lookback(x_present, y_present, omega, age_myr)
