"""Named camera configs (configs/cameras/*.yaml)."""
from __future__ import annotations

import math
from typing import Any

import yaml

from .context import CameraProfile
from .profiles import config_dir


def load_camera_config(name: str) -> dict[str, Any]:
    path = config_dir() / "cameras" / f"{name}.yaml"
    if not path.exists():
        available = sorted(p.stem for p in (config_dir() / "cameras").glob("*.yaml"))
        raise FileNotFoundError(f"no camera config '{name}' (available: {available})")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def hfov_for_frame(long_side_fov_deg: float, width: int, height: int) -> float:
    """Horizontal FOV of the *displayed* frame, given the FOV along its longer side."""
    ratio = width / max(width, height)
    return math.degrees(2 * math.atan(math.tan(math.radians(long_side_fov_deg) / 2) * ratio))


def camera_from_config(name: str, width: int, height: int) -> tuple[CameraProfile, str]:
    """CameraProfile for a frame of the given size, plus a human-readable provenance note."""
    cfg = load_camera_config(name)
    hfov = hfov_for_frame(float(cfg["hfov_deg"]), width, height)
    kind = cfg.get("provenance", {}).get("hfov_deg", {}).get("kind", "unknown")
    note = f"camera '{cfg['name']}': horizontal FOV {hfov:.0f} deg ({kind}, not calibrated)"
    return CameraProfile(hfov_deg=hfov, width=width, height=height, projection=cfg.get("projection", "perspective")), note
