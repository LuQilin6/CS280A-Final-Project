"""Render a whole transition video from an image or clip."""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Iterator

import cv2
import numpy as np

from ..core.context import CameraProfile
from ..core.profiles import AnimalProfile
from ..io.decode import SourceInfo, iter_linear_frames
from ..io.video import VideoSink, frame_to_output
from .render import TransitionRenderer
from .timeline import TransitionConfig, moment_at


class ClipCursor:
    """Walk through a clip at a variable speed (frames repeat when slow, are skipped when fast).

    The clip loops when it runs out, so a transition longer than the clip still has footage.
    A still image always returns the same frame.
    """

    def __init__(self, path: str | Path, info: SourceInfo):
        self.path, self.info = path, info
        self._gen = self._frames()
        self.current = next(self._gen)
        self.idx = 0
        self.pos = 0.0

    def _frames(self) -> Iterator[np.ndarray]:
        while True:
            produced = False
            for f in iter_linear_frames(self.path, self.info):
                produced = True
                yield f
            if self.info.is_image or not produced:
                return

    def advance(self, source_frames: float) -> np.ndarray:
        self.pos += source_frames
        target = int(self.pos)
        while self.idx < target:
            try:
                self.current = next(self._gen)
            except StopIteration:
                break
            self.idx += 1
        return self.current


def draw_labels(img: np.ndarray, lines: list[str]) -> np.ndarray:
    out = img.copy()
    scale = max(out.shape[1] / 1600.0, 0.5)
    font, thick = cv2.FONT_HERSHEY_SIMPLEX, max(int(round(1.5 * scale)), 1)
    line_h = int(30 * scale)
    box_w = int(max(cv2.getTextSize(t, font, 0.65 * scale, thick)[0][0] for t in lines) + 24 * scale)
    overlay = out.copy()
    cv2.rectangle(overlay, (0, 0), (box_w, int(line_h * len(lines) + 14 * scale)), (0, 0, 0), -1)
    out = cv2.addWeighted(overlay, 0.55, out, 0.45, 0)
    for i, text in enumerate(lines):
        cv2.putText(out, text, (int(12 * scale), int(line_h * (i + 1))), font, 0.65 * scale, (255, 255, 255), thick, cv2.LINE_AA)
    return out


def render_transition_video(
    input_path: str | Path,
    info: SourceInfo,
    camera: CameraProfile,
    cfg: TransitionConfig,
    profiles: dict[str, AnimalProfile],
    reference: AnimalProfile,
    out_path: str | Path,
    fps_out: float = 30.0,
    view: str = "full",
    canvas_width_px: int = 1600,
    labels: bool = True,
    max_seconds: float | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> list[str]:
    renderer = TransitionRenderer(profiles, camera, reference, options={"canvas_width_px": canvas_width_px})
    # A fixed canvas wide enough for the widest animal keeps the output size constant.
    fovs = [p.get("geometry.total_horizontal_fov_deg") for p in profiles.values()]
    az_half = max([f / 2 for f in fovs if f] + [camera.hfov_deg / 2])
    el_half = max([p.get("rendering.vertical_fov_deg") / 2 for p in profiles.values()
                   if p.get("rendering.vertical_fov_deg")] + [camera.vfov_deg / 2])

    cursor = ClipCursor(input_path, info)
    src_per_out = (info.fps / fps_out) if not info.is_image else 0.0
    total = cfg.duration_s if max_seconds is None else min(cfg.duration_s, max_seconds)
    n_out = int(total * fps_out)
    sink = VideoSink(out_path, fps_out)
    fixed_size: tuple[int, int] | None = None
    features = lambda a, b: renderer.blended_features(profiles[a], profiles[b])
    try:
        for i in range(n_out):
            moment = moment_at(cfg, i / fps_out, features)
            speed = renderer.spatial_params(moment.source, moment.target, moment.progress)["speed"]
            src = cursor.advance(src_per_out * speed)
            frame = renderer.render(src, moment.source, moment.target, moment.progress)
            img = frame_to_output(frame, camera.center_ppd, view, az_half, el_half, canvas_width_px)
            if view == "crop":
                if fixed_size is None:
                    fixed_size = (img.shape[1], img.shape[0])
                elif (img.shape[1], img.shape[0]) != fixed_size:
                    img = cv2.resize(img, fixed_size, interpolation=cv2.INTER_CUBIC)
            if labels:
                img = draw_labels(img, renderer.labels(moment.source, moment.target, moment.progress, moment.active_feature))
            sink.write(img)
            if progress:
                progress(i + 1, n_out)
    finally:
        sink.close()
    return renderer.notes
