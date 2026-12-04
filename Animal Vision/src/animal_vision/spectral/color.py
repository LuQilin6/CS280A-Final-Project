"""Receptor-response module and display-mapping module.

Kept separate on purpose: receptor responses are the biology-based part;
the display mapping (how a 2-channel signal is painted on an RGB screen) is
a visualisation choice and is configured separately (`display_basis`).
"""
from __future__ import annotations

import numpy as np

from ..core.context import ProcessingContext, VisionFrame
from ..core.pipeline import VisionModule
from .receptors import UV_CUTOFF_NM, receptor_matrix
from .uv import estimate_uv


def _is_identity(ctx: ProcessingContext) -> bool:
    return ctx.profile.get("spectral_vision.color_mapping_model") == "identity"


class ReceptorResponse(VisionModule):
    """frame.rgb (linear) -> frame.channels {receptor name: HxW}, white = 1.

    UV receptors take their signal from the UV estimate; if UV is missing the
    channel is recorded in frame.missing_channels instead of being faked.
    """

    name = "receptors"
    requires = ("spectral_vision.receptor_peaks_nm",)

    def __call__(self, frame: VisionFrame, ctx: ProcessingContext) -> VisionFrame:
        if _is_identity(ctx):
            return frame
        p = ctx.profile
        peaks = p.require("spectral_vision.receptor_peaks_nm")
        names = p.get("spectral_vision.receptor_names") or [f"R{i}" for i in range(len(peaks))]
        matrix = receptor_matrix(peaks)

        frame.channels, frame.missing_channels = {}, []
        for name, peak, row in zip(names, peaks, matrix):
            if peak < UV_CUTOFF_NM:
                if frame.uv is None:
                    frame.uv = estimate_uv(frame.rgb, ctx.options.get("uv_method", "missing"))
                if frame.uv.uv is None:
                    frame.missing_channels.append(name)
                    ctx.note(f"{name} (UV) channel MISSING: {frame.uv.notes}")
                else:
                    frame.channels[name] = frame.uv.uv.astype(np.float32) * frame.valid
                    ctx.note(f"{name} (UV) channel from '{frame.uv.method}': {frame.uv.notes}")
            else:
                frame.channels[name] = (frame.rgb @ row).astype(np.float32)
            if name in frame.channels:
                frame.snap(f"02_receptor_{name}", frame.channels[name])
        return frame


class DisplayMapping(VisionModule):
    """Paint receptor channels on the screen: display = sum_i Q_i * basis_i.

    With a missing channel the remaining channel(s) are shown as greyscale
    rather than inventing the missing one.
    """

    name = "display"
    requires = ()

    def __call__(self, frame: VisionFrame, ctx: ProcessingContext) -> VisionFrame:
        if _is_identity(ctx):
            frame.display = frame.rgb
            return frame
        basis = ctx.profile.require("spectral_vision.display_basis")
        missing_mode = ctx.profile.get("spectral_vision.missing_channel_display", "greyscale")
        if frame.missing_channels and missing_mode == "greyscale":
            avail = list(frame.channels.values())
            grey = np.mean(avail, axis=0) if avail else np.zeros_like(frame.valid, dtype=np.float32)
            frame.display = np.repeat(grey[..., None], 3, axis=2).astype(np.float32)
            ctx.note(
                f"missing {frame.missing_channels}: rendered from remaining channels as greyscale "
                f"(the real animal would see an extra UV dimension)"
            )
        else:
            if frame.missing_channels:
                ctx.note(
                    f"missing {frame.missing_channels}: shown as zero in the false-colour display only "
                    f"(NOT a claim of zero reflectance)"
                )
            h, w = frame.valid.shape
            out = np.zeros((h, w, 3), dtype=np.float32)
            for name, q in frame.channels.items():
                out += q[..., None] * np.asarray(basis[name], dtype=np.float32)
            frame.display = out
        frame.snap("80_display", frame.display)
        return frame
