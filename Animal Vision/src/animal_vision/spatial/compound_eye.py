"""Compound-eye simulation (bee-lite).

Model
-----
Each ommatidium integrates light over a Gaussian acceptance function and the
eye samples the world on a hexagonal lattice:

  1. blur every receptor channel with the acceptance Gaussian (FWHM = 2.355 sigma),
  2. sample the blurred image at the centres of a pointy-top hex lattice with
     centre spacing = interommatidial angle,
  3. 'hex' mode: paint each hexagonal cell with its sampled value (optionally with
     cell borders); 'smooth' mode: reconstruct a continuous image from the samples.

The acceptance angle is NOT in the source documents. It is derived from the
stated acuity: the Gaussian MTF equals `acuity_mtf_criterion` at the acuity
cutoff (about 3.2 deg FWHM for 0.25 CPD at 0.1). Acceptance angle and sampling
density are independent parameters: the profile may set
`eye_structure.acceptance_angle_deg` to override the derived value.

This module replaces the generic acuity filter for compound eyes (the
VariableAcuity module steps aside) so the image is not filtered twice. The
lattice is anchored to the canvas centre, i.e. fixed in the head frame, so it
does not move between video frames.

Not modelled: non-uniform ommatidial spacing and the localized high-acuity patch.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from ..core.context import ProcessingContext, VisionFrame
from ..core.pipeline import VisionModule
from .acuity import apply_variable_blur, sigma_deg_from_cutoff

FWHM_PER_SIGMA = 2.0 * math.sqrt(2.0 * math.log(2.0))      # 2.3548


@dataclass
class HexGrid:
    sample_x: np.ndarray       # float32 (H,W): x (pixel-index coords) of the centre of each pixel's cell
    sample_y: np.ndarray
    cell_id: np.ndarray        # int64 (H,W)
    spacing_px: float


def build_hex_grid(height: int, width: int, spacing_px: float) -> HexGrid:
    """Pointy-top hexagonal lattice with the given centre-to-centre spacing, anchored at the canvas centre."""
    s = spacing_px / math.sqrt(3.0)                          # circumradius
    xs = (np.arange(width, dtype=np.float64) + 0.5) - width / 2
    ys = (np.arange(height, dtype=np.float64) + 0.5) - height / 2
    X, Y = np.meshgrid(xs, ys)
    q = (math.sqrt(3.0) / 3.0 * X - Y / 3.0) / s
    r = (2.0 / 3.0 * Y) / s
    x_c, z_c = q, r
    y_c = -x_c - z_c
    rx, ry, rz = np.round(x_c), np.round(y_c), np.round(z_c)
    dx, dy, dz = np.abs(rx - x_c), np.abs(ry - y_c), np.abs(rz - z_c)
    fix_x = (dx > dy) & (dx > dz)
    fix_y = ~fix_x & (dy > dz)
    fix_z = ~fix_x & ~fix_y
    rx2 = np.where(fix_x, -ry - rz, rx)
    rz2 = np.where(fix_z, -rx - ry, rz)
    cx = s * math.sqrt(3.0) * (rx2 + rz2 / 2.0)
    cy = s * 1.5 * rz2
    return HexGrid(
        sample_x=(cx + width / 2 - 0.5).astype(np.float32),
        sample_y=(cy + height / 2 - 0.5).astype(np.float32),
        cell_id=(rx2.astype(np.int64) * 100003 + rz2.astype(np.int64)),
        spacing_px=spacing_px,
    )


def cell_borders(cell_id: np.ndarray) -> np.ndarray:
    """Bool mask of pixels on a boundary between two cells."""
    edges = np.zeros(cell_id.shape, dtype=bool)
    edges[:, :-1] |= cell_id[:, :-1] != cell_id[:, 1:]
    edges[:-1, :] |= cell_id[:-1, :] != cell_id[1:, :]
    return edges


def acceptance_fwhm_deg(acuity_cpd: float, mtf_criterion: float) -> float:
    return FWHM_PER_SIGMA * float(sigma_deg_from_cutoff(acuity_cpd, mtf_criterion))


class CompoundEye(VisionModule):
    """Reads:  frame.channels, frame.valid, frame.ppd, eye_structure.*, spatial_vision.acuity_cpd.
    Writes: frame.channels (hex-sampled), frame.valid (cells whose centre was observed),
            frame.hex_edges (cell borders, for the overlay). No-op for camera eyes.
    Options: compound_mode = 'hex' (default) | 'smooth';  hex_borders = True | False.
    """

    name = "compound_eye"
    requires = ()

    def __init__(self) -> None:
        self._grids: dict[tuple, HexGrid] = {}

    def _grid(self, h: int, w: int, spacing_px: float) -> HexGrid:
        key = (h, w, round(spacing_px, 4))
        grid = self._grids.get(key)
        if grid is None:
            grid = build_hex_grid(h, w, spacing_px)
            self._grids = {key: grid}
        return grid

    def __call__(self, frame: VisionFrame, ctx: ProcessingContext) -> VisionFrame:
        p = ctx.profile
        if p.get("eye_structure.type") != "compound_eye" or not frame.channels:
            return frame
        ia = float(p.require("eye_structure.interommatidial_angle_deg"))
        acuity = float(p.require("spatial_vision.acuity_cpd"))
        crit = ctx.options.get("mtf_criterion") or p.get("rendering.acuity_mtf_criterion", 0.1)
        fwhm = p.get("eye_structure.acceptance_angle_deg")
        derived = fwhm is None
        if derived:
            fwhm = acceptance_fwhm_deg(acuity, crit)
        sigma_px = float(fwhm) / FWHM_PER_SIGMA * frame.ppd
        spacing_px = ia * frame.ppd
        if spacing_px < 3:
            ctx.note(f"compound eye: a {ia} deg cell is only {spacing_px:.1f} px at {frame.ppd:.1f} px/deg; raise process_ppd")
        ctx.note(
            f"compound eye: {ia} deg lattice, acceptance angle {float(fwhm):.1f} deg FWHM "
            f"({'derived from ' + str(acuity) + ' CPD' if derived else 'from profile'}); "
            f"polarization and non-uniform spacing are not modelled"
        )

        h, w = frame.valid.shape
        grid = self._grid(h, w, spacing_px)
        mode = ctx.options.get("compound_mode", "hex")
        names = list(frame.channels)
        blurred = apply_variable_blur([frame.channels[n] for n in names], frame.valid, np.full((h, 1), sigma_px))

        vf = frame.valid.astype(np.float32)
        remap = lambda a: cv2.remap(a, grid.sample_x, grid.sample_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        weight = remap(vf)
        centre_valid = weight >= 0.5
        denom = np.maximum(weight, 1e-3)

        for name, b in zip(names, blurred):
            cells = remap(b) / denom * centre_valid
            if mode == "smooth":
                s = max(0.5 * spacing_px, 0.5)
                cv = centre_valid.astype(np.float32)
                cells = cv2.GaussianBlur(cells * cv, (0, 0), s) / np.maximum(cv2.GaussianBlur(cv, (0, 0), s), 1e-4)
                cells = cells * vf
            frame.channels[name] = cells.astype(np.float32)
            frame.snap(f"03_compound_{name}", cells)

        if mode == "smooth":
            frame.hex_edges = None
        elif mode == "hex":
            frame.valid = centre_valid
            frame.hex_edges = cell_borders(grid.cell_id) & centre_valid
        else:
            raise ValueError("compound_mode must be 'hex' or 'smooth'")
        return frame
