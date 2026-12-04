"""Video/image writing and output framing (reading lives in decode.py)."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np

from ..core.colorspace import to_u8
from ..core.context import VisionFrame

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


class VideoSink:
    """Write uint8 RGB frames to mp4 (re-encoded to H.264 with ffmpeg if available)."""

    def __init__(self, path: str | Path, fps: float):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fps = fps
        self._writer: cv2.VideoWriter | None = None
        self._tmp = self.path.with_suffix(".tmp.mp4")

    def write(self, rgb_u8: np.ndarray) -> None:
        if self._writer is None:
            h, w = rgb_u8.shape[:2]
            self._writer = cv2.VideoWriter(str(self._tmp), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h))
        self._writer.write(cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR))

    def close(self) -> None:
        if self._writer is None:
            return
        self._writer.release()
        if shutil.which("ffmpeg"):
            subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-i", str(self._tmp), "-c:v", "libx264",
                 "-pix_fmt", "yuv420p", str(self.path)],
                check=True,
            )
            self._tmp.unlink(missing_ok=True)
        else:
            self._tmp.replace(self.path)


def save_image(path: str | Path, rgb_u8: np.ndarray) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR))


UNOBSERVED_LINEAR = 0.0     # inside the animal's FOV but not seen by the camera: black border
BLIND_LINEAR = 0.02         # outside the animal's field of view (blind area): dark grey


def _grey_u8(linear: float) -> np.ndarray:
    """A neutral grey as a (3,) uint8 colour."""
    return to_u8(np.full((1, 1), linear, dtype=np.float32))[0, 0]


def compose_full(
    frame: VisionFrame,
    canvas_az_half_deg: float | None = None,
    canvas_el_half_deg: float | None = None,
    canvas_width_px: int | None = None,
) -> np.ndarray:
    """Paint the processed region onto a canvas showing the animal's whole field of view.

    Colour code: the observed image; BLACK border = inside the animal's FOV but not
    observed by the camera (its width is the FOV difference); dark grey = blind area
    (outside the FOV). Passing a larger canvas than the animal's FOV (e.g. the
    widest animal in a transition) keeps the output size fixed while the FOV changes.
    """
    az_c = canvas_az_half_deg or frame.fov_az_half_deg
    el_c = canvas_el_half_deg or frame.fov_el_half_deg
    width = int(canvas_width_px or frame.canvas_width_px or 2400)
    ppd_c = width / (2 * az_c)
    height = max(int(round(2 * el_c * ppd_c)), 1)

    az = (np.arange(width) + 0.5) / ppd_c - az_c
    el = el_c - (np.arange(height) + 0.5) / ppd_c
    in_az = np.abs(az) <= frame.fov_az_half_deg
    in_el = np.abs(el) <= frame.fov_el_half_deg
    canvas = np.full((height, width, 3), _grey_u8(BLIND_LINEAR), dtype=np.uint8)
    canvas[np.ix_(in_el, in_az)] = _grey_u8(UNOBSERVED_LINEAR)

    region = to_u8(frame.display)
    valid = frame.valid.astype(np.uint8)
    scale = ppd_c / frame.ppd
    h2, w2 = max(int(round(region.shape[0] * scale)), 1), max(int(round(region.shape[1] * scale)), 1)
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    region = cv2.resize(region, (w2, h2), interpolation=interp)
    valid = cv2.resize(valid, (w2, h2), interpolation=cv2.INTER_NEAREST).astype(bool)

    y0 = int(round(height / 2 - h2 / 2))
    x0 = int(round(width / 2 - w2 / 2))
    ys, xs = max(y0, 0), max(x0, 0)
    ye, xe = min(y0 + h2, height), min(x0 + w2, width)
    if ye > ys and xe > xs:
        sub = canvas[ys:ye, xs:xe]
        m = valid[ys - y0: ye - y0, xs - x0: xe - x0]
        sub[m] = region[ys - y0: ye - y0, xs - x0: xe - x0][m]

    if frame.binocular_deg:
        for sign in (-1, 1):
            x = int(round(width / 2 + sign * frame.binocular_deg / 2 * ppd_c))
            if 0 <= x < width:
                canvas[:, max(x - 1, 0): x + 1] = (0, 140, 140)
    return canvas


def frame_to_output(
    frame: VisionFrame,
    src_ppd: float,
    view: str = "full",
    canvas_az_half_deg: float | None = None,
    canvas_el_half_deg: float | None = None,
    canvas_width_px: int | None = None,
) -> np.ndarray:
    """Final sRGB uint8 image.

    full: the animal's whole field of view (see compose_full).
    crop: only the observed region, scaled back to the source's angular scale,
          so it can be compared side by side with the original frame.
    """
    if view == "full":
        return compose_full(frame, canvas_az_half_deg, canvas_el_half_deg, canvas_width_px)
    if view != "crop":
        raise ValueError("view must be 'full' or 'crop'")
    ys, xs = np.where(frame.valid)
    if len(ys) == 0:
        raise ValueError("nothing observed: the valid region is empty")
    crop = frame.display[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1]
    scale = max(src_ppd / frame.ppd, 1.0)
    out = to_u8(crop)
    if scale > 1.0:
        out = cv2.resize(out, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return out
