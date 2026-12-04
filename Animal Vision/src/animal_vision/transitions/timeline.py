"""Transition timeline: where are we between two animals, and how far along is each feature.

Two modes (implementation plan, section 7):
  sequential    one visual feature at a time, in `features` order, keeping the earlier ones
  simultaneous  every feature moves together over the segment (animal -> animal)

Layout:  [hold on animal 0] [segment 0 ... hold] [segment 1 ... hold] ...
Intermediate states are ARTISTIC transition states, not real animal visual systems.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

from .interpolation import ease

FEATURES = ("color", "fov", "acuity", "regional", "eye", "temporal")
FEATURE_TITLES = {
    "color": "Colour receptors",
    "fov": "Field of view",
    "acuity": "Spatial acuity",
    "regional": "Regional acuity",
    "eye": "Eye structure",
    "temporal": "Temporal speed",
}


@dataclass
class TransitionConfig:
    animals: list[str]
    segment_s: float = 6.0
    hold_s: float = 1.5
    mode: str = "sequential"
    easing: str = "smoothstep"
    features: tuple[str, ...] = FEATURES

    def __post_init__(self) -> None:
        if len(self.animals) < 2:
            raise ValueError("a transition needs at least two animals")
        if self.mode not in ("sequential", "simultaneous"):
            raise ValueError("mode must be 'sequential' or 'simultaneous'")
        bad = set(self.features) - set(FEATURES)
        if bad:
            raise ValueError(f"unknown features {sorted(bad)}; available: {FEATURES}")

    @property
    def n_segments(self) -> int:
        return len(self.animals) - 1

    @property
    def duration_s(self) -> float:
        return self.hold_s + self.n_segments * (self.segment_s + self.hold_s)


def stage_progress(
    x: float, feats: Sequence[str], mode: str, easing: str
) -> tuple[dict[str, float], str | None]:
    """Progress of every feature at position x in [0,1] along one segment.

    sequential: the features in `feats` take turns (equal shares of the segment); earlier
    ones stay at 1, later ones at 0. simultaneous: all move together.
    Returns (progress, active feature or None).
    """
    progress = {f: 0.0 for f in FEATURES}
    active = None
    if mode == "simultaneous":
        for f in feats:
            progress[f] = ease(x, easing)
        return progress, ("all" if 0 < x < 1 else None)
    k = len(feats)
    for i, f in enumerate(feats):
        progress[f] = ease(x * k - i, easing)
        if 0 < x * k - i < 1:
            active = f
    return progress, active


@dataclass
class Moment:
    segment: int
    source: str
    target: str
    progress: dict[str, float] = field(default_factory=dict)
    phase: str = "hold"                     # 'hold' or 'transition'
    active_feature: str | None = None


def moment_at(
    cfg: TransitionConfig,
    t: float,
    applicable: Callable[[str, str], Sequence[str]] | None = None,
) -> Moment:
    """State at time t. `applicable(source, target)` lists the features that actually differ
    (so sequential mode does not waste time on features that do not change)."""
    t = min(max(t, 0.0), cfg.duration_s)
    if t < cfg.hold_s:
        seg, local, phase_hold, after = 0, 0.0, True, False
    else:
        u = t - cfg.hold_s
        span = cfg.segment_s + cfg.hold_s
        seg = min(int(u // span), cfg.n_segments - 1)
        local = u - seg * span
        phase_hold = local >= cfg.segment_s
        after = phase_hold
    src, dst = cfg.animals[seg], cfg.animals[seg + 1]
    feats = [f for f in cfg.features if applicable is None or f in applicable(src, dst)]
    progress = {f: 0.0 for f in FEATURES}
    active = None

    if after:
        progress = {f: 1.0 for f in FEATURES}
        return Moment(seg, src, dst, progress, "hold", None)
    if phase_hold or not feats:
        return Moment(seg, src, dst, progress, "hold", None)

    x = local / cfg.segment_s
    if cfg.mode == "simultaneous":
        for f in FEATURES:
            progress[f] = ease(x, cfg.easing) if f in feats else 0.0
        active = "all" if 0 < x < 1 else None
    else:
        k = len(feats)
        for i, f in enumerate(feats):
            progress[f] = ease(x * k - i, cfg.easing)
            if 0 < x * k - i < 1:
                active = f
        # features that do not apply stay at the source value
    return Moment(seg, src, dst, progress, "transition", active)


@dataclass
class KeyframeTimeline:
    """Timeline tied to the clip's own time, e.g. a camera that descends while recording.

    `times[i]` is the clip time (seconds) at which animal i's state has been fully
    reached. Between two keyframes the features change over exactly that stretch of
    the clip, one at a time (sequential) or together (simultaneous). Before the first
    keyframe the first animal is shown; after the last, the last animal.
    The times are the caller's estimate of when the camera reaches each animal's height.
    """

    animals: list[str]
    times: list[float]
    mode: str = "sequential"
    easing: str = "smoothstep"
    features: tuple[str, ...] = FEATURES

    def __post_init__(self) -> None:
        if len(self.animals) < 2:
            raise ValueError("a transition needs at least two animals")
        if len(self.times) != len(self.animals):
            raise ValueError(f"need one keyframe time per animal ({len(self.animals)}), got {len(self.times)}")
        if any(b <= a for a, b in zip(self.times, self.times[1:])):
            raise ValueError("keyframe times must be strictly increasing")
        if self.mode not in ("sequential", "simultaneous"):
            raise ValueError("mode must be 'sequential' or 'simultaneous'")
        bad = set(self.features) - set(FEATURES)
        if bad:
            raise ValueError(f"unknown features {sorted(bad)}; available: {FEATURES}")

    def moment_at(
        self, t: float, applicable: Callable[[str, str], Sequence[str]] | None = None
    ) -> Moment:
        n = len(self.animals)
        if t <= self.times[0]:
            return Moment(0, self.animals[0], self.animals[1], {f: 0.0 for f in FEATURES}, "hold", None)
        if t >= self.times[-1]:
            return Moment(n - 2, self.animals[-2], self.animals[-1], {f: 1.0 for f in FEATURES}, "hold", None)
        seg = max(i for i in range(n - 1) if self.times[i] <= t)
        src, dst = self.animals[seg], self.animals[seg + 1]
        feats = [f for f in self.features if applicable is None or f in applicable(src, dst)]
        x = (t - self.times[seg]) / (self.times[seg + 1] - self.times[seg])
        progress, active = stage_progress(x, feats, self.mode, self.easing) if feats else ({f: 0.0 for f in FEATURES}, None)
        return Moment(seg, src, dst, progress, "transition", active)
