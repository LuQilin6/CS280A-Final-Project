"""Illustrative playback speed from flicker fusion frequency (FFF).

    playback_speed = human_FFF / animal_FFF

This is an ARTISTIC visualisation of relative temporal sensitivity, not a
scientifically established conversion of subjective time. A real temporal
response function cannot be derived from FFF alone, and on ordinary
30-60 fps footage a low-pass at 51-78 Hz would be invisible, so only the
playback ratio is implemented.
"""
from __future__ import annotations

from ..core.profiles import AnimalProfile


def playback_speed(animal: AnimalProfile, reference: AnimalProfile) -> float | None:
    """Return the speed factor (<1 slower, >1 faster) or None if an FFF is unknown."""
    a = animal.get("temporal_vision.flicker_fusion_hz")
    r = reference.get("temporal_vision.flicker_fusion_hz")
    if a is None or r is None:
        return None
    return float(r) / float(a)
