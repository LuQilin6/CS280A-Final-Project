"""Perspective image -> angular canvas (azimuth / elevation, linear in degrees).

The canvas is an equirectangular patch centred on the viewing direction.
Each canvas pixel is a ray (azimuth, elevation); we find where that ray hits
the source image. Rays outside the source image are *unobserved* (valid=False),
never stretched or invented.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..core.context import CameraProfile


@dataclass
class CanvasMaps:
    map_x: np.ndarray        # float32 (H,W): source x for each canvas pixel
    map_y: np.ndarray        # float32 (H,W)
    valid: np.ndarray        # bool (H,W): ray lands inside the source image
    az_deg: np.ndarray       # (W,) azimuth of each column, right positive
    el_deg: np.ndarray       # (H,) elevation of each row, up positive
    ppd: float


def build_canvas_maps(camera: CameraProfile, az_half_deg: float, el_half_deg: float, ppd: float) -> CanvasMaps:
    width = max(int(round(2 * az_half_deg * ppd)), 1)
    height = max(int(round(2 * el_half_deg * ppd)), 1)
    az = (np.arange(width, dtype=np.float64) + 0.5) / ppd - az_half_deg
    el = el_half_deg - (np.arange(height, dtype=np.float64) + 0.5) / ppd
    AZ, EL = np.meshgrid(np.radians(az), np.radians(el))

    dx = np.cos(EL) * np.sin(AZ)
    dy = np.sin(EL)
    dz = np.cos(EL) * np.cos(AZ)

    in_front = dz > 1e-3
    safe_dz = np.where(in_front, dz, 1.0)
    f = camera.focal_px
    cx = (camera.width - 1) / 2
    cy = (camera.height - 1) / 2
    u = f * dx / safe_dz + cx
    v = cy - f * dy / safe_dz

    valid = in_front & (u >= 0) & (u <= camera.width - 1) & (v >= 0) & (v <= camera.height - 1)
    map_x = np.where(valid, u, -1).astype(np.float32)
    map_y = np.where(valid, v, -1).astype(np.float32)
    return CanvasMaps(map_x, map_y, valid, az, el, ppd)
