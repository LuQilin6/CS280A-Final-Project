"""Shared data structures: camera, per-frame state, processing context."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .colorspace import to_u8
from .profiles import AnimalProfile


@dataclass(frozen=True)
class CameraProfile:
    """Pinhole (perspective) camera. FOV is an input assumption, not measured."""

    hfov_deg: float
    width: int
    height: int
    projection: str = "perspective"

    def __post_init__(self) -> None:
        if self.projection != "perspective":
            raise NotImplementedError(
                f"projection '{self.projection}' is not implemented yet (only 'perspective')"
            )
        if not 0 < self.hfov_deg < 180:
            raise ValueError("hfov_deg must be in (0, 180) for a perspective camera")

    @property
    def focal_px(self) -> float:
        return (self.width / 2) / math.tan(math.radians(self.hfov_deg) / 2)

    @property
    def vfov_deg(self) -> float:
        return math.degrees(2 * math.atan(math.tan(math.radians(self.hfov_deg) / 2) * self.height / self.width))

    @property
    def center_ppd(self) -> float:
        """Pixels per degree at the image centre (it grows towards the edges)."""
        return self.focal_px * math.pi / 180


@dataclass
class UVEstimate:
    """Synthetic UV channel. ``uv is None`` means UV is MISSING, not zero."""

    method: str
    uv: np.ndarray | None = None
    valid: np.ndarray | None = None
    confidence: np.ndarray | None = None
    notes: str = ""


@dataclass
class VisionFrame:
    """State passed from module to module for one frame."""

    source: np.ndarray                      # linear RGB, source geometry (H,W,3)
    keep_stages: bool = False
    rgb: np.ndarray | None = None           # linear RGB on the angular canvas
    valid: np.ndarray | None = None         # bool (H,W): observed and inside the animal's FOV
    ppd: float | None = None                # processing pixels per degree
    src_ppd: float | None = None            # the source image's own pixels per degree (centre)
    az_half_deg: float | None = None        # extent of the processed (observed) region
    el_half_deg: float | None = None
    fov_az_half_deg: float | None = None    # the animal's full field of view
    fov_el_half_deg: float | None = None
    canvas_width_px: int | None = None      # width of the full-FOV display canvas
    binocular_deg: float | None = None      # set when the binocular overlap should be drawn
    hex_edges: np.ndarray | None = None     # bool mask of compound-eye cell borders
    channels: dict[str, np.ndarray] = field(default_factory=dict)   # receptor responses
    missing_channels: list[str] = field(default_factory=list)
    uv: UVEstimate | None = None
    display: np.ndarray | None = None       # linear RGB for display
    stages: dict[str, np.ndarray] = field(default_factory=dict)     # label -> sRGB uint8

    def snap(self, label: str, image: np.ndarray) -> None:
        if self.keep_stages:
            self.stages[label] = to_u8(image)


@dataclass
class ProcessingContext:
    profile: AnimalProfile
    camera: CameraProfile
    reference: AnimalProfile | None = None
    options: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def note(self, message: str) -> None:
        if message not in self.notes:
            self.notes.append(message)
