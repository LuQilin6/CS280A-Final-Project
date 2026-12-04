"""Render one intermediate frame between two animals.

Continuous parameters are interpolated:
  field of view   linear
  acuity          logarithmic (it spans orders of magnitude)
  regional acuity ratio peripheral/peak, linear
  playback speed  linear

Discrete structure is NOT interpolated (receptor matrices of different
dimension are incompatible). Instead both ends are rendered with the same
spatial settings and blended in linear display light:
  colour          animal A's receptor model <-> animal B's
  eye structure   camera eye <-> compound eye

Acuity is capped at the source's own Nyquist limit, so a 64 CPD "human"
start does not sit invisibly above what the footage can show.
Intermediate states are artistic transition states, not real animal vision.
"""
from __future__ import annotations

import copy
import re
from typing import Sequence

import numpy as np

from ..core.context import CameraProfile, ProcessingContext, VisionFrame
from ..core.pipeline import Pipeline
from ..core.profiles import AnimalProfile
from ..presets import build_pipeline
from .interpolation import lerp, log_lerp
from .timeline import FEATURE_TITLES


def band_ratio(p: AnimalProfile) -> float:
    """Peripheral / peak acuity for a horizontal-band retina; 1.0 for uniform or unmodelled."""
    if p.get("spatial_vision.acuity_distribution") != "horizontal_band":
        return 1.0
    cmin = p.get("spatial_vision.acuity_distribution_parameters.peripheral_acuity_cpd")
    peak = p.get("spatial_vision.acuity_cpd")
    return float(cmin) / float(peak) if cmin and peak else 1.0


def applicable_features(a: AnimalProfile, b: AnimalProfile) -> list[str]:
    """Features that actually differ between two profiles."""
    feats = []
    sa, sb = a.data.get("spectral_vision", {}), b.data.get("spectral_vision", {})
    if (sa.get("color_mapping_model"), sa.get("receptor_peaks_nm")) != (sb.get("color_mapping_model"), sb.get("receptor_peaks_nm")):
        feats.append("color")
    fa, fb = a.get("geometry.total_horizontal_fov_deg"), b.get("geometry.total_horizontal_fov_deg")
    if fa is not None and fb is not None and fa != fb:
        feats.append("fov")
    ca, cb = a.get("spatial_vision.acuity_cpd"), b.get("spatial_vision.acuity_cpd")
    if ca is not None and cb is not None and ca != cb:
        feats.append("acuity")
    if abs(band_ratio(a) - band_ratio(b)) > 1e-6:
        feats.append("regional")
    if a.get("eye_structure.type") != b.get("eye_structure.type"):
        feats.append("eye")
    ta, tb = a.get("temporal_vision.flicker_fusion_hz"), b.get("temporal_vision.flicker_fusion_hz")
    if ta is not None and tb is not None and ta != tb:
        feats.append("temporal")
    return feats


class TransitionRenderer:
    def __init__(
        self,
        profiles: dict[str, AnimalProfile],
        camera: CameraProfile,
        reference: AnimalProfile,
        options: dict | None = None,
    ):
        self.profiles = profiles
        self.camera = camera
        self.reference = reference
        # Fixed processing resolution = the source's own, so canvas sizes never change mid-transition.
        self.options = {"process_ppd": camera.center_ppd, **(options or {})}
        self.src_nyquist = camera.center_ppd / 2
        self._pipelines: dict[tuple, Pipeline] = {}
        self.notes: list[str] = []
        self._note_keys: set[str] = set()

    # -- parameters ------------------------------------------------------
    def speed(self, name: str) -> float:
        a = self.profiles[name].get("temporal_vision.flicker_fusion_hz")
        r = self.reference.get("temporal_vision.flicker_fusion_hz")
        return float(r) / float(a) if a and r else 1.0

    def spatial_params(self, a: str, b: str, prog: dict[str, float]) -> dict:
        pa, pb = self.profiles[a], self.profiles[b]
        fov = lerp(pa.get("geometry.total_horizontal_fov_deg"), pb.get("geometry.total_horizontal_fov_deg"), prog["fov"])
        raw0 = pa.get("spatial_vision.acuity_cpd")
        raw1 = pb.get("spatial_vision.acuity_cpd")
        nominal = log_lerp(raw0, raw1, prog["acuity"])
        a0 = min(raw0, self.src_nyquist) if raw0 else raw0
        a1 = min(raw1, self.src_nyquist) if raw1 else raw1
        acuity = log_lerp(a0, a1, prog["acuity"])
        ratio = lerp(band_ratio(pa), band_ratio(pb), prog["regional"])
        vfov = lerp(pa.get("rendering.vertical_fov_deg"), pb.get("rendering.vertical_fov_deg"), prog["fov"])
        return {"fov": fov, "acuity": acuity, "acuity_nominal": nominal, "ratio": ratio, "vfov": vfov,
                "speed": lerp(self.speed(a), self.speed(b), prog["temporal"])}

    def _variant(self, a: str, b: str, sp: dict, spectral_from: str, eye_from: str) -> AnimalProfile:
        pb = self.profiles[b]
        data = copy.deepcopy(pb.data)
        data.setdefault("geometry", {})["total_horizontal_fov_deg"] = sp["fov"]
        data["spectral_vision"] = copy.deepcopy(self.profiles[spectral_from].data["spectral_vision"])
        data["eye_structure"] = copy.deepcopy(self.profiles[eye_from].data["eye_structure"])
        data.setdefault("rendering", {})["vertical_fov_deg"] = sp["vfov"]
        sv: dict = {"acuity_cpd": sp["acuity"]}
        if sp["ratio"] < 0.999 and sp["acuity"]:
            sigma = (pb.get("spatial_vision.acuity_distribution_parameters.band_sigma_deg")
                     or self.profiles[a].get("spatial_vision.acuity_distribution_parameters.band_sigma_deg") or 10.0)
            sv.update(acuity_distribution="horizontal_band",
                      acuity_distribution_parameters={"peripheral_acuity_cpd": sp["acuity"] * sp["ratio"],
                                                      "band_sigma_deg": sigma})
        else:
            sv.update(acuity_distribution="uniform", acuity_distribution_parameters=None)
        data["spatial_vision"] = sv
        return AnimalProfile(species=f"{a}->{b}", common_name=f"{a}->{b}", data=data, provenance={})

    def _pipeline(self, key: tuple) -> Pipeline:
        if key not in self._pipelines:
            self._pipelines[key] = build_pipeline()
        return self._pipelines[key]

    # -- rendering -------------------------------------------------------
    def render(self, src_lin: np.ndarray, a: str, b: str, prog: dict[str, float]) -> VisionFrame:
        sp = self.spatial_params(a, b, prog)
        tc, te = prog["color"], prog["eye"]
        colour_set = [(n, w) for n, w in ((a, 1 - tc), (b, tc)) if w > 1e-6]
        eye_set = [(n, w) for n, w in ((a, 1 - te), (b, te)) if w > 1e-6]

        acc: np.ndarray | None = None
        valid: np.ndarray | None = None
        template: VisionFrame | None = None
        for cname, cw in colour_set:
            for ename, ew in eye_set:
                profile = self._variant(a, b, sp, cname, ename)
                ctx = ProcessingContext(profile, self.camera, self.reference, options=dict(self.options))
                frame = self._pipeline((cname, ename)).run(src_lin, ctx)
                for n in ctx.notes:
                    key = re.sub(r"[0-9.]+", "#", n)          # numbers change every frame: keep one example
                    if key not in self._note_keys:
                        self._note_keys.add(key)
                        self.notes.append(n)
                w = cw * ew
                acc = frame.display * w if acc is None else acc + frame.display * w
                valid = frame.valid if valid is None else (valid | frame.valid)
                template = frame
        assert template is not None and acc is not None and valid is not None

        out = VisionFrame(source=src_lin)
        out.display, out.valid, out.ppd, out.src_ppd = acc.astype(np.float32), valid, template.ppd, template.src_ppd
        out.az_half_deg, out.el_half_deg = template.az_half_deg, template.el_half_deg
        out.fov_az_half_deg = (sp["fov"] or self.camera.hfov_deg) / 2
        out.fov_el_half_deg = (sp["vfov"] or self.camera.vfov_deg) / 2
        out.canvas_width_px = template.canvas_width_px
        return out

    def labels(self, a: str, b: str, prog: dict[str, float], active: str | None) -> list[str]:
        sp = self.spatial_params(a, b, prog)
        pa, pb = self.profiles[a], self.profiles[b]
        head = f"{pa.common_name.split(' (')[0]} -> {pb.common_name.split(' (')[0]}"
        lines = [head]
        if active and active != "all":
            lines.append(f"{FEATURE_TITLES[active]}")
        parts = []
        if sp["fov"] is not None:
            parts.append(f"FOV {sp['fov']:.0f} deg")
        if sp["acuity_nominal"]:
            text = f"acuity {sp['acuity_nominal']:.1f} CPD"
            if sp["acuity_nominal"] > self.src_nyquist + 1e-6:
                text += f" (shown <= {self.src_nyquist:.1f}: source-limited)"
            parts.append(text)
        parts.append(f"speed {sp['speed']:.2f}x")
        lines.append("  ".join(parts))
        return lines

    @staticmethod
    def blended_features(a: AnimalProfile, b: AnimalProfile) -> Sequence[str]:
        return applicable_features(a, b)
