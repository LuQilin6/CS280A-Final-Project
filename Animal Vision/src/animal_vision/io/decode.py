"""Input decoding: images via OpenCV, videos via ffmpeg -> linear BT.709 floats.

Why not cv2.VideoCapture for video? iPhone clips are usually HDR (HLG,
BT.2020, 10-bit) and stored rotated. Read naively they come out washed out
and with wrong colours, which would corrupt every colour-vision model. Here
ffmpeg decodes 10-bit YUV with the right matrix and applies the rotation,
and we convert the transfer function ourselves.

HLG -> SDR (simple, documented approximation, no Dolby Vision metadata):
  1. inverse HLG OETF (ITU-R BT.2100) -> scene-linear E in BT.2020 primaries
  2. BT.2020 -> BT.709 primaries (linear matrix)
  3. exposure so HLG reference white (signal 0.75, E = 0.265) -> 1.0
  4. soft shoulder above 0.8 so highlights do not hard-clip
"""
from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from ..core.colorspace import srgb_to_linear
from .video import IMAGE_EXTS

HLG_A, HLG_B, HLG_C = 0.17883277, 0.28466892, 0.55991073
HLG_REFERENCE_WHITE_E = 0.265          # scene-linear E at HLG signal 0.75

BT2020_TO_BT709 = np.array(
    [[1.6605, -0.5876, -0.0728],
     [-0.1246, 1.1329, -0.0083],
     [-0.0182, -0.1006, 1.1187]],
    dtype=np.float32,
)


@dataclass
class SourceInfo:
    width: int               # after rotation and optional downscale
    height: int
    fps: float
    n_frames: int
    is_image: bool
    transfer: str = "sdr"    # 'sdr' or 'hlg'
    rotation: int = 0
    src_width: int = 0       # as decoded by ffmpeg before downscale (display orientation)
    src_height: int = 0
    exposure_ev: float = 0.0  # gain applied after decoding, in stops


def is_image(path: str | Path) -> bool:
    return Path(path).suffix.lower() in IMAGE_EXTS


def hlg_inverse_oetf(e: np.ndarray) -> np.ndarray:
    e = np.clip(np.asarray(e, dtype=np.float32), 0.0, 1.0)
    low = e ** 2 / 3.0
    high = (np.exp((e - HLG_C) / HLG_A) + HLG_B) / 12.0
    return np.where(e <= 0.5, low, high).astype(np.float32)


def soft_shoulder(x: np.ndarray, knee: float = 0.8) -> np.ndarray:
    """Identity below `knee`; smoothly compress to 1.0 above it."""
    span = 1.0 - knee
    over = np.maximum(x - knee, 0.0)
    return np.where(x <= knee, x, knee + span * (1.0 - np.exp(-over / span))).astype(np.float32)


def hlg_to_scene709(rgb_signal: np.ndarray) -> np.ndarray:
    """HLG BT.2020 RGB signal -> linear BT.709, reference white = 1.0 (values may exceed 1)."""
    e = hlg_inverse_oetf(rgb_signal)
    lin = e @ BT2020_TO_BT709.T
    return np.maximum(lin / HLG_REFERENCE_WHITE_E, 0.0)


def hlg_rgb_to_linear709(rgb_signal: np.ndarray, exposure_ev: float = 0.0) -> np.ndarray:
    """HLG signal -> display-referred linear BT.709 in [0,1] after exposure gain and soft shoulder."""
    return soft_shoulder(hlg_to_scene709(rgb_signal) * np.float32(2.0 ** exposure_ev))


def _need_ffmpeg() -> None:
    if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
        raise FileNotFoundError("ffmpeg/ffprobe are required to read video (brew install ffmpeg)")


def probe(path: str | Path, max_long_side: int | None = 1920) -> SourceInfo:
    if is_image(path):
        img = cv2.imread(str(path))
        if img is None:
            raise FileNotFoundError(f"cannot read image {path}")
        h, w = img.shape[:2]
        return SourceInfo(w, h, 0.0, 1, True, src_width=w, src_height=h)

    _need_ffmpeg()
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_streams", "-of", "json", str(path)],
        capture_output=True, text=True,
    )
    streams = json.loads(out.stdout or "{}").get("streams", [])
    if out.returncode != 0 or not streams:
        raise FileNotFoundError(f"cannot read video {path}: {out.stderr.strip()}")
    s = streams[0]
    w, h = int(s["width"]), int(s["height"])
    rotation = 0
    for sd in s.get("side_data_list", []):
        if "rotation" in sd:
            rotation = int(round(sd["rotation"]))
    if abs(rotation) % 180 == 90:
        w, h = h, w                                  # display orientation
    num, den = (s.get("r_frame_rate") or "30/1").split("/")
    fps = float(num) / float(den or 1)
    trc = s.get("color_transfer", "")
    if trc == "smpte2084":
        raise NotImplementedError("PQ (HDR10) video is not supported yet; use HLG or SDR")
    transfer = "hlg" if trc == "arib-std-b67" else "sdr"
    n = int(s.get("nb_frames") or 0)

    src_w, src_h = w, h
    if max_long_side and max(w, h) > max_long_side:
        scale = max_long_side / max(w, h)
        w, h = int(round(w * scale / 2)) * 2, int(round(h * scale / 2)) * 2
    return SourceInfo(w, h, fps, n, False, transfer, rotation, src_w, src_h)


def _iter_signal_frames(
    path: str | Path, info: SourceInfo, max_frames: int | None = None, stride: int = 1
) -> Iterator[np.ndarray]:
    """Yield decoded frames as float32 RGB signal in [0,1] (still gamma/HLG encoded)."""
    _need_ffmpeg()
    vf = f"scale={info.width}:{info.height}:flags=area"
    if info.transfer == "hlg":
        vf += ":in_color_matrix=bt2020"
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v:0", "-vf", vf + ",format=rgb48le",
           "-f", "rawvideo", "-pix_fmt", "rgb48le", "-"]
    nbytes = info.width * info.height * 3 * 2
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    i = emitted = 0
    try:
        while True:
            buf = proc.stdout.read(nbytes)
            if len(buf) < nbytes:
                break
            if i % stride == 0:
                raw = np.frombuffer(buf, dtype="<u2").reshape(info.height, info.width, 3)
                yield raw.astype(np.float32) / 65535.0
                emitted += 1
                if max_frames is not None and emitted >= max_frames:
                    break
            i += 1
    finally:
        proc.stdout.close()
        proc.terminate()
        proc.wait()


def estimate_auto_exposure_ev(
    path: str | Path,
    info: SourceInfo,
    target: float = 0.8,
    percentile: float = 95.0,
    n_samples: int = 10,
    ev_range: tuple[float, float] = (-3.0, 0.5),
) -> float:
    """One constant gain per clip (no per-frame flicker).

    Chooses the gain that puts the `percentile` luminance of a sample of frames
    at `target` (the soft shoulder starts at 0.8), so ~5% of pixels may compress.
    Only a brightness choice: chromaticity, and therefore the colour-vision
    models, are unaffected.
    """
    scale = min(1.0, 480 / max(info.width, info.height))
    small = replace(
        info,
        width=max(int(round(info.width * scale / 2)) * 2, 2),
        height=max(int(round(info.height * scale / 2)) * 2, 2),
    )
    stride = max(1, (info.n_frames or n_samples * 6) // n_samples)
    samples = []
    for sig in _iter_signal_frames(path, small, max_frames=n_samples, stride=stride):
        lin = hlg_to_scene709(sig) if info.transfer == "hlg" else srgb_to_linear(sig)
        lum = 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]
        samples.append(lum[::2, ::2].ravel())
    if not samples:
        return 0.0
    p = float(np.percentile(np.concatenate(samples), percentile))
    if p <= 1e-6:
        return 0.0
    return float(np.clip(np.log2(target / p), *ev_range))


def iter_linear_frames(
    path: str | Path,
    info: SourceInfo,
    max_frames: int | None = None,
    stride: int = 1,
) -> Iterator[np.ndarray]:
    """Yield linear-light BT.709 float32 RGB frames (H,W,3), white ~= 1."""
    if info.is_image:
        img = cv2.imread(str(path))
        yield srgb_to_linear(cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0)
        return
    for signal in _iter_signal_frames(path, info, max_frames, stride):
        if info.transfer == "hlg":
            yield hlg_rgb_to_linear709(signal, info.exposure_ev)
        else:
            yield srgb_to_linear(signal) * np.float32(2.0 ** info.exposure_ev)
