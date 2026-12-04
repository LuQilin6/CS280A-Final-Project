"""Projection module (source -> observed angular region) and FOV overlay module.

Design (v2): we only *process* the region the camera actually observed, at a
resolution chosen from the animal's acuity (and never above the source's own).
The animal's full field of view is drawn later, at display time, around that
region (see io.video.compose_full). This avoids the old behaviour of
resampling a whole 250-295 deg canvas, which threw away real detail.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..core.context import CameraProfile, ProcessingContext, VisionFrame
from ..core.pipeline import VisionModule
from .projection import CanvasMaps, build_canvas_maps

DEFAULT_PROCESS_PPD = 20.0
MIN_PROCESS_PPD = 8.0
ACUITY_OVERSAMPLING = 2.5       # process at 2.5x the acuity cutoff (Nyquist needs 2x)


def process_ppd(ctx: ProcessingContext, src_ppd: float) -> float:
    """Pixels/degree used for processing: enough for the animal's acuity, never above the source."""
    p = ctx.profile
    override = ctx.options.get("process_ppd") or p.get("rendering.process_ppd")
    if override:
        return min(src_ppd, float(override))
    peak = p.get("spatial_vision.acuity_cpd")
    want = max(ACUITY_OVERSAMPLING * float(peak), MIN_PROCESS_PPD) if peak else DEFAULT_PROCESS_PPD
    return min(src_ppd, want)


class CanvasProjection(VisionModule):
    """Resample the observed part of the source onto an azimuth/elevation grid.

    Reads:  frame.source, geometry.total_horizontal_fov_deg (optional),
            rendering.vertical_fov_deg / canvas_width_px / process_ppd.
    Writes: frame.rgb, frame.valid, frame.ppd, frame.src_ppd,
            frame.az_half_deg / el_half_deg      (extent of the processed region),
            frame.fov_az_half_deg / fov_el_half_deg (the animal's full FOV),
            frame.canvas_width_px                 (width of the full-FOV display canvas).

    If the animal's total FOV is null (e.g. the bee) only the camera's own
    angular region is used and a note is recorded; nothing is invented.
    """

    name = "projection"
    requires = ()

    def __init__(self) -> None:
        self._cache: dict[tuple, CanvasMaps] = {}

    def __call__(self, frame: VisionFrame, ctx: ProcessingContext) -> VisionFrame:
        p, cam = ctx.profile, ctx.camera
        total = p.get("geometry.total_horizontal_fov_deg")
        if total is None:
            ctx.note(f"{p.species}: total FOV unknown -> using only the camera's {cam.hfov_deg:.0f} deg")
            total = cam.hfov_deg
        vfov = p.get("rendering.vertical_fov_deg") or cam.vfov_deg

        az_half = min(total / 2, cam.hfov_deg / 2)          # processed region = animal FOV ∩ camera FOV
        el_half = min(vfov / 2, cam.vfov_deg / 2)
        src_ppd = cam.center_ppd
        ppd = process_ppd(ctx, src_ppd)

        key = (cam, round(az_half, 4), round(el_half, 4), round(ppd, 4))
        maps = self._cache.get(key)
        if maps is None:
            maps = build_canvas_maps(cam, az_half, el_half, ppd)
            self._cache = {key: maps}                       # keep only the current maps

        src = frame.source
        ratio = src_ppd / ppd
        if ratio > 1.05:
            # Pre-filter so downsampling to the processing resolution does not alias.
            src = cv2.GaussianBlur(src, (0, 0), 0.45 * ratio)
        rgb = cv2.remap(src, maps.map_x, maps.map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        rgb[~maps.valid] = 0.0

        frame.rgb = rgb
        frame.valid = maps.valid
        frame.ppd = ppd
        frame.src_ppd = src_ppd
        frame.az_half_deg = az_half
        frame.el_half_deg = el_half
        frame.fov_az_half_deg = total / 2
        frame.fov_el_half_deg = vfov / 2
        frame.canvas_width_px = int(ctx.options.get("canvas_width_px") or p.get("rendering.canvas_width_px") or 2400)
        frame.snap("01_region", rgb)
        return frame


class FovOverlay(VisionModule):
    """Darken unobserved pixels, draw compound-eye cell borders, flag binocular overlap.

    Reads/writes: frame.display. Purely visual; has no effect on the data.
    """

    name = "overlay"
    requires = ()

    def __call__(self, frame: VisionFrame, ctx: ProcessingContext) -> VisionFrame:
        if frame.display is None or frame.valid is None:
            return frame
        out = frame.display.copy()
        if frame.hex_edges is not None and ctx.options.get("hex_borders", True):
            out[frame.hex_edges] *= 0.45
        out[~frame.valid] = 0.012                           # dark grey in linear light (~ sRGB 29/255)
        if ctx.options.get("show_binocular"):
            frame.binocular_deg = ctx.profile.get("geometry.binocular_overlap_deg")
        frame.display = out
        frame.snap("90_overlay", out)
        return frame
