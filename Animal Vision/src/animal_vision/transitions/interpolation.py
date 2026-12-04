"""Easing and parameter interpolation. Unknown (None) values are held, never invented."""
from __future__ import annotations

import math


def ease(t: float, kind: str = "smoothstep") -> float:
    t = min(max(float(t), 0.0), 1.0)
    if kind == "linear":
        return t
    if kind == "smoothstep":
        return t * t * (3 - 2 * t)
    if kind == "cosine":
        return 0.5 - 0.5 * math.cos(math.pi * t)
    raise ValueError(f"unknown easing '{kind}' (linear, smoothstep, cosine)")


def lerp(a: float | None, b: float | None, t: float) -> float | None:
    """p(t) = (1 - t) a + t b. If one end is unknown, hold the other; if both, None."""
    if a is None and b is None:
        return None
    if a is None:
        return b
    if b is None:
        return a
    return (1 - t) * a + t * b


def log_lerp(a: float | None, b: float | None, t: float) -> float | None:
    """Geometric interpolation for parameters spanning orders of magnitude (e.g. acuity)."""
    if a is None or b is None or a <= 0 or b <= 0:
        return lerp(a, b, t)
    return math.exp((1 - t) * math.log(a) + t * math.log(b))
