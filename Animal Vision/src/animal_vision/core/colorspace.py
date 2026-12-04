"""sRGB <-> linear light. All vision maths happens in linear light."""
from __future__ import annotations

import numpy as np


def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(x, dtype=np.float32), 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1 / 2.4) - 0.055).astype(np.float32)


def to_u8(linear: np.ndarray) -> np.ndarray:
    """Linear float (H,W) or (H,W,3) -> sRGB uint8 (H,W,3)."""
    arr = np.asarray(linear, dtype=np.float32)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=2)
    return (linear_to_srgb(arr) * 255.0 + 0.5).astype(np.uint8)
