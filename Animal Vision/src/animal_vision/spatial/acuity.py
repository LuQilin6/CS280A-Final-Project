"""Spatial acuity: CPD -> Gaussian blur, optionally varying across the field.

Model
-----
An acuity of `c` cycles/degree is turned into a Gaussian point-spread with
MTF(nu) = exp(-2 pi^2 sigma^2 nu^2). We define the acuity cutoff as the
frequency where the MTF has fallen to `m` (default 0.1, an ASSUMED criterion):

    sigma_deg = sqrt(-ln m / (2 pi^2)) / c

For horizontal-band retinas (dog, rat) the cutoff varies with elevation phi
(relative to the animal's viewing direction, not the world horizon):

    c(phi) = c_min + (c_max - c_min) * exp(-phi^2 / (2 s^2))

c_min and s are not in the source documents; they are ASSUMED and configurable.
We never sharpen: if the canvas cannot represent the cutoff (cutoff >= canvas
Nyquist = ppd/2) the filter is simply inactive there.

Blur is applied per receptor channel, with normalised convolution so that
unobserved (invalid) pixels do not bleed black into the image.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from ..core.context import ProcessingContext, VisionFrame
from ..core.pipeline import VisionModule

MIN_SIGMA_PX = 0.3        # below this the blur is invisible; skip it


def sigma_deg_from_cutoff(cutoff_cpd: np.ndarray | float, mtf_criterion: float = 0.1) -> np.ndarray | float:
    return math.sqrt(-math.log(mtf_criterion) / (2 * math.pi ** 2)) / np.asarray(cutoff_cpd, dtype=np.float64)


def cutoff_map(height: int, ppd: float, peak_cpd: float, distribution: str, params: dict | None) -> np.ndarray:
    """Per-row cutoff in CPD, shape (H,1). Canvas centre row = elevation 0."""
    if distribution == "uniform":
        return np.full((height, 1), peak_cpd, dtype=np.float64)
    if distribution == "horizontal_band":
        params = params or {}
        c_min = params.get("peripheral_acuity_cpd")
        s = params.get("band_sigma_deg")
        if c_min is None or s is None:
            raise ValueError("horizontal_band needs peripheral_acuity_cpd and band_sigma_deg in the profile")
        el = (height / 2 - (np.arange(height) + 0.5)) / ppd
        return (c_min + (peak_cpd - c_min) * np.exp(-(el ** 2) / (2 * s ** 2)))[:, None]
    raise NotImplementedError(f"acuity_distribution '{distribution}' is not implemented yet (uniform, horizontal_band)")


def _hat(sig: np.ndarray, levels: np.ndarray, k: int) -> np.ndarray:
    """Piecewise-linear interpolation weight of blur level k at per-pixel sigma."""
    w = np.zeros_like(sig)
    if k > 0:
        m = (sig >= levels[k - 1]) & (sig <= levels[k])
        w[m] = ((sig - levels[k - 1]) / (levels[k] - levels[k - 1]))[m]
    if k < len(levels) - 1:
        lo = (sig >= levels[k]) if k == 0 else (sig > levels[k])
        m = lo & (sig <= levels[k + 1])
        w[m] = ((levels[k + 1] - sig) / (levels[k + 1] - levels[k]))[m]
    return w


def apply_variable_blur(
    arrays: list[np.ndarray], valid: np.ndarray, sigma_px: np.ndarray, n_levels: int = 6
) -> list[np.ndarray]:
    """Blur each (H,W) array with a per-pixel Gaussian sigma (in pixels)."""
    h, w = valid.shape
    sig = np.broadcast_to(np.asarray(sigma_px, dtype=np.float32), (h, w)).copy()
    sig[sig < MIN_SIGMA_PX] = 0.0
    vf = valid.astype(np.float32)
    if sig.max() <= 0:
        return [a * vf for a in arrays]

    levels = np.concatenate([[0.0], np.geomspace(0.4, max(float(sig.max()), 0.41), n_levels)]).astype(np.float32)
    sig = np.clip(sig, 0, levels[-1])
    outs = [np.zeros((h, w), dtype=np.float32) for _ in arrays]
    for k, s in enumerate(levels):
        wk = _hat(sig, levels, k)
        if not wk.any():
            continue
        if s == 0:
            for a, o in zip(arrays, outs):
                o += wk * (a * vf)
        else:
            bv = np.maximum(cv2.GaussianBlur(vf, (0, 0), float(s)), 1e-4)
            for a, o in zip(arrays, outs):
                o += wk * (cv2.GaussianBlur(a * vf, (0, 0), float(s)) / bv)
    return [o * vf for o in outs]


class VariableAcuity(VisionModule):
    """Low-pass the receptor channels to the animal's (spatially varying) acuity.

    Reads:  frame.channels (or frame.rgb for identity-colour profiles), frame.valid, frame.ppd,
            spatial_vision.acuity_cpd / acuity_distribution(_parameters).
    Writes: the same arrays, blurred.
    """

    name = "acuity"
    requires = ("spatial_vision.acuity_cpd",)

    def __call__(self, frame: VisionFrame, ctx: ProcessingContext) -> VisionFrame:
        p = ctx.profile
        if p.get("eye_structure.type") == "compound_eye":
            ctx.note("acuity: handled by the compound-eye acceptance filter (not filtered twice)")
            return frame
        peak = p.require("spatial_vision.acuity_cpd")
        dist = p.get("spatial_vision.acuity_distribution", "uniform")
        params = p.get("spatial_vision.acuity_distribution_parameters")
        crit = ctx.options.get("mtf_criterion") or p.get("rendering.acuity_mtf_criterion", 0.1)

        h, _ = frame.valid.shape
        cutoff = cutoff_map(h, frame.ppd, peak, dist, params)
        sigma_px = sigma_deg_from_cutoff(cutoff, crit) * frame.ppd

        nyquist = frame.ppd / 2
        if peak >= nyquist:
            ctx.note(
                f"acuity: canvas Nyquist is {nyquist:.1f} CPD but {p.species} peak acuity is {peak:.2f} CPD, "
                f"so the filter is limited by resolution at the sharpest rows"
            )
        else:
            ctx.note(f"acuity: {p.species} cutoff {peak:.2f} CPD, canvas Nyquist {nyquist:.1f} CPD")

        if frame.channels:
            names = list(frame.channels)
            blurred = apply_variable_blur([frame.channels[n] for n in names], frame.valid, sigma_px)
            for n, b in zip(names, blurred):
                frame.channels[n] = b
                frame.snap(f"03_acuity_{n}", b)
        else:
            planes = [frame.rgb[..., i] for i in range(3)]
            blurred = apply_variable_blur(planes, frame.valid, sigma_px)
            frame.rgb = np.stack(blurred, axis=2)
            frame.snap("03_acuity_rgb", frame.rgb)
        return frame
