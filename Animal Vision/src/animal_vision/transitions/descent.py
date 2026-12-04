"""Animal-vision transition driven by a real clip, e.g. a camera lowered by hand.

The camera height change comes from the footage itself (real parallax and
occlusion). This module only decides WHEN each visual feature changes, using a
KeyframeTimeline of clip times. The keyframe times are an estimate of when the
camera reaches each animal's height; they are not measured.

The 'temporal' feature changes the playback speed. Frames are repeated when the
speed is below 1 and skipped when above, so the output is a little longer or
shorter than the clip. Pass retime=False to keep real time.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from ..core.colorspace import to_u8
from ..core.context import CameraProfile
from ..core.profiles import AnimalProfile
from ..io.decode import SourceInfo, iter_linear_frames
from ..io.video import VideoSink, frame_to_output
from .render import TransitionRenderer
from .timeline import FEATURE_TITLES, FEATURES, KeyframeTimeline
from .video import draw_labels


def draw_feature_bars(img: np.ndarray, progress: dict[str, float], features: list[str], active: str | None) -> np.ndarray:
    """Small panel at the bottom-left: one bar per feature that changes in this segment."""
    if not features:
        return img
    out = img.copy()
    scale = max(out.shape[1] / 1600.0, 0.5)
    font, thick = cv2.FONT_HERSHEY_SIMPLEX, max(int(round(1.2 * scale)), 1)
    row_h, label_w, bar_w, pad = int(24 * scale), int(190 * scale), int(150 * scale), int(10 * scale)
    h, w = out.shape[:2]
    panel_h = row_h * len(features) + 2 * pad
    y0 = h - panel_h - pad
    overlay = out.copy()
    cv2.rectangle(overlay, (pad, y0), (pad + label_w + bar_w + 3 * pad, y0 + panel_h), (0, 0, 0), -1)
    out = cv2.addWeighted(overlay, 0.55, out, 0.45, 0)
    for i, f in enumerate(features):
        y = y0 + pad + (i + 1) * row_h - int(7 * scale)
        colour = (80, 220, 255) if f == active else (210, 210, 210)
        cv2.putText(out, FEATURE_TITLES[f], (2 * pad, y), font, 0.5 * scale, colour, thick, cv2.LINE_AA)
        x0 = 2 * pad + label_w
        cv2.rectangle(out, (x0, y - int(12 * scale)), (x0 + bar_w, y), (90, 90, 90), 1)
        fill = int(bar_w * min(max(progress.get(f, 0.0), 0.0), 1.0))
        if fill > 0:
            cv2.rectangle(out, (x0, y - int(12 * scale)), (x0 + fill, y), colour, -1)
    return out


def render_descent_video(
    input_path: str | Path,
    info: SourceInfo,
    camera: CameraProfile,
    timeline: KeyframeTimeline,
    profiles: dict[str, AnimalProfile],
    reference: AnimalProfile,
    out_path: str | Path,
    view: str = "full",
    canvas_width_px: int = 1600,
    labels: bool = True,
    compare: bool = False,
    stride: int = 2,
    start_s: float = 0.0,
    end_s: float | None = None,
    retime: bool = True,
    progress: Callable[[int, int], None] | None = None,
) -> list[str]:
    renderer = TransitionRenderer(profiles, camera, reference, options={"canvas_width_px": canvas_width_px})
    fovs = [p.get("geometry.total_horizontal_fov_deg") for p in profiles.values()]
    az_half = max([f / 2 for f in fovs if f] + [camera.hfov_deg / 2])
    el_half = max([p.get("rendering.vertical_fov_deg") / 2 for p in profiles.values()
                   if p.get("rendering.vertical_fov_deg")] + [camera.vfov_deg / 2])
    features_for = lambda a, b: renderer.blended_features(profiles[a], profiles[b])

    fps_out = info.fps / stride
    n_source = int(info.n_frames / stride) if info.n_frames else 0
    sink = VideoSink(out_path, fps_out)
    fixed_size: tuple[int, int] | None = None
    acc = 0.0
    written = 0
    try:
        for n, src in enumerate(iter_linear_frames(input_path, info, stride=stride)):
            t = n * stride / info.fps
            if t < start_s:
                continue
            if end_s is not None and t > end_s:
                break
            moment = timeline.moment_at(t, features_for)
            sp = renderer.spatial_params(moment.source, moment.target, moment.progress)
            frame = renderer.render(src, moment.source, moment.target, moment.progress)
            img = frame_to_output(frame, camera.center_ppd, view, az_half, el_half, canvas_width_px)
            if view == "crop":
                if fixed_size is None:
                    fixed_size = (img.shape[1], img.shape[0])
                elif (img.shape[1], img.shape[0]) != fixed_size:
                    img = cv2.resize(img, fixed_size, interpolation=cv2.INTER_CUBIC)
            if labels:
                img = draw_labels(img, renderer.labels(moment.source, moment.target, moment.progress, moment.active_feature)
                                  + [f"clip time {t:5.1f} s"])
                img = draw_feature_bars(img, moment.progress, features_for(moment.source, moment.target), moment.active_feature)
            if compare:
                h = img.shape[0]
                left = to_u8(src)
                left = cv2.resize(left, (max(int(left.shape[1] * h / left.shape[0]), 1), h), interpolation=cv2.INTER_AREA)
                img = np.concatenate([left, img], axis=1)
            acc += (1.0 / sp["speed"]) if retime else 1.0
            count = int(acc)
            acc -= count
            for _ in range(count):
                sink.write(img)
                written += 1
            if progress:
                progress(n + 1, n_source)
    finally:
        sink.close()
    renderer.notes.append(f"{written} output frames at {fps_out:.1f} fps from clip time {start_s:.1f}"
                          f"{'' if end_s is None else f' to {end_s:.1f}'} s")
    return renderer.notes
