"""Synthetic UV estimation.

Ordinary RGB video carries no UV information. This module never pretends
otherwise:

  missing      -> UV is absent (uv=None). Default. NOT treated as zero reflectance.
  color_prior  -> crude ARTISTIC guess from colour (sky bright, foliage dark).
                  Low confidence; not physically measured.

Planned: material lookup + segmentation, reference texture transfer, and an
external calibrated UV channel (see the implementation plan, section 6.1).
"""
from __future__ import annotations

import cv2
import numpy as np

from ..core.context import UVEstimate

METHODS = ("missing", "color_prior")


def estimate_uv(rgb_linear: np.ndarray, method: str = "missing") -> UVEstimate:
    if method == "missing":
        return UVEstimate(method="missing", notes="UV unavailable: not derivable from RGB")
    if method == "color_prior":
        r, g, b = rgb_linear[..., 0], rgb_linear[..., 1], rgb_linear[..., 2]
        lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
        # UV signal = (guessed UV reflectance ratio) x (visible brightness as an
        # illumination proxy), so shadows stay dark in UV too.
        ratio = np.full(r.shape, 0.4, dtype=np.float32)        # neutral guess
        sky = (b > 1.05 * r) & (b >= 0.95 * g) & (lum > 0.15)
        foliage = (g > r) & (g > 1.05 * b)
        ratio[sky] = 1.0
        ratio[foliage] = 0.08
        ratio = cv2.GaussianBlur(ratio, (0, 0), 2.0)
        uv = (ratio * lum).astype(np.float32)
        return UVEstimate(
            method="color_prior",
            uv=uv,
            valid=np.ones(r.shape, dtype=bool),
            confidence=np.full(r.shape, 0.15, dtype=np.float32),
            notes="ARTISTIC colour-based UV guess (sky bright, foliage dark); not physical UV",
        )
    raise ValueError(f"unknown UV method '{method}' (available: {METHODS}; external/material/texture are planned)")
