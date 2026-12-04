"""Click-to-pick polygon tool for drawing the zone in a notebook.

Requires the interactive matplotlib backend (`%matplotlib widget`, ipympl).
Left-click adds a corner, drag a corner to move it, right-click a corner to
delete it (right-click elsewhere removes the last one). Read the result
from `picker.polygon` (normalized [0, 1] coords, same format as
`ClipConfig.zone_polygon`).
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon


class ZonePicker:
    GRAB_PX = 10  # screen-pixel radius for grabbing a corner

    def __init__(self, img: np.ndarray, polygon: list[tuple[float, float]] | None = None,
                 title: str = ""):
        self.h, self.w = img.shape[:2]
        self.points: list[tuple[float, float]] = [
            (x * (self.w - 1), y * (self.h - 1)) for x, y in (polygon or [])]
        self._drag: int | None = None  # index of the corner being dragged

        self.fig, self.ax = plt.subplots(figsize=(10, 10 * self.h / self.w))
        self.ax.imshow(img)
        self.ax.set_title(f"{title}  |  click: add  |  drag: move  |  right-click: delete", fontsize=10)
        self.ax.axis("off")
        self.patch = Polygon(np.zeros((0, 2)), closed=True, fc=(1, 0, 1, 0.3), ec="m", lw=2)
        self.ax.add_patch(self.patch)
        (self.dots,) = self.ax.plot([], [], "o", color="yellow", mec="k", ms=7)
        self.fig.canvas.mpl_connect("button_press_event", self._on_press)
        self.fig.canvas.mpl_connect("motion_notify_event", self._on_move)
        self.fig.canvas.mpl_connect("button_release_event", self._on_release)
        self._redraw()
        plt.show()

    def _hit(self, event) -> int | None:
        """Index of the corner under the cursor, if any."""
        if not self.points:
            return None
        screen = self.ax.transData.transform(self.points)
        d = np.hypot(screen[:, 0] - event.x, screen[:, 1] - event.y)
        return int(d.argmin()) if d.min() < self.GRAB_PX else None

    def _on_press(self, event):
        if event.inaxes is not self.ax or getattr(self.fig.canvas.toolbar, "mode", ""):
            return  # ignore clicks outside the image or while zooming/panning
        hit = self._hit(event)
        if event.button == 1:
            if hit is None:
                self.points.append((event.xdata, event.ydata))
                hit = len(self.points) - 1
            self._drag = hit
        elif event.button == 3 and self.points:
            self.points.pop(hit if hit is not None else -1)
        self._redraw()

    def _on_move(self, event):
        if self._drag is None or event.xdata is None:
            return
        x = float(np.clip(event.xdata, 0, self.w - 1))
        y = float(np.clip(event.ydata, 0, self.h - 1))
        self.points[self._drag] = (x, y)
        self._redraw()

    def _on_release(self, event):
        self._drag = None

    def _redraw(self):
        pts = np.array(self.points).reshape(-1, 2)
        self.patch.set_xy(pts if len(pts) >= 3 else np.zeros((0, 2)))
        self.dots.set_data(pts[:, 0], pts[:, 1])
        self.fig.canvas.draw_idle()

    @property
    def polygon(self) -> list[tuple[float, float]]:
        """Corners in normalized [0, 1] coords, rounded for pasting into config."""
        return [(round(x / (self.w - 1), 3), round(y / (self.h - 1), 3)) for x, y in self.points]
