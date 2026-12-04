"""Data preparation for the alternate-reality zone pipeline.

Turns a fixed-camera clip into everything downstream stages need:
frames, a fixed zone mask, a clean background plate, representative frames,
and depth / Canny conditioning maps. All functions are pure and reusable;
`notebooks/01_data_prep.ipynb` is the thin driver.
"""
from __future__ import annotations

import json
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

Size = tuple[int, int]  # (width, height)


# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
@dataclass
class ClipConfig:
    name: str
    video: Path
    # Zone polygon as (x, y) in *normalized* [0, 1] coords, so it survives
    # resolution changes. Ignored if `zone_mask_png` is given.
    zone_polygon: list[tuple[float, float]] = field(default_factory=list)
    zone_mask_png: Path | None = None
    # Optional manual picks {role: frame_index}; overrides auto-selection.
    selected_frames: dict[str, int] = field(default_factory=dict)


@dataclass
class PrepConfig:
    root: Path = Path(".")
    size: Size = (1024, 576)          # working resolution (multiples of 64)
    fps: float = 10                   # extraction rate
    max_frames: int | None = None
    stabilize: bool = True            # register frames to frame 0 (handheld drift)
    stab_crop: float = 0.04           # crop this fraction per side to hide warped borders
    hdr_exposure: float = 3.0         # HLG (iPhone HDR) -> SDR brightness; ~3 matches Apple's rendering
    canny: tuple[int, int] = (100, 200)
    depth_model: str = "depth-anything/Depth-Anything-V2-Small-hf"
    device: str = "auto"              # auto -> cuda / mps / cpu
    plate_samples: int = 60           # frames used for the median plate
    fg_thresh: int = 30               # |frame - plate| threshold for foreground
    boundary_px: int = 15             # half-width of the zone boundary band
    overwrite: bool = False

    # Output locations (relative to root)
    def frames_dir(self, clip: str) -> Path: return self.root / "data/frames" / clip
    def mask_path(self, clip: str) -> Path: return self.root / "data/masks" / f"{clip}_zone.png"
    def plate_path(self, clip: str) -> Path: return self.root / "data/plates" / f"{clip}.png"
    def selected_dir(self, clip: str) -> Path: return self.root / "data/selected" / clip
    def cond_dir(self, clip: str, kind: str) -> Path: return self.root / "data/conditioning" / clip / kind
    def figure_path(self, clip: str) -> Path: return self.root / "outputs/figures" / f"data_prep_{clip}.png"
    def manifest_path(self) -> Path: return self.root / "data/manifest.json"


# ----------------------------------------------------------------------------
# I/O helpers
# ----------------------------------------------------------------------------
def read_rgb(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def write_rgb(path: Path, img: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(path), img)
    return path


def list_frames(frames_dir: Path) -> list[Path]:
    return sorted(frames_dir.glob("frame_*.png"))


# ----------------------------------------------------------------------------
# Video decoding (with HDR -> SDR tone mapping)
# ----------------------------------------------------------------------------
def ffmpeg_exe() -> str:
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def video_info(video: Path) -> dict:
    cap = cv2.VideoCapture(str(video))
    info = dict(fps=cap.get(cv2.CAP_PROP_FPS),
                frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
                width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    cap.release()
    probe = subprocess.run([ffmpeg_exe(), "-hide_banner", "-i", str(video)],
                           capture_output=True, text=True).stderr
    info["hdr"] = "arib-std-b67" in probe  # HLG transfer (iPhone HDR video)
    return info


# BT.2020 -> BT.709 primaries (linear light)
_BT2020_TO_BT709 = np.array([[1.6605, -0.5876, -0.0728],
                             [-0.1246, 1.1329, -0.0083],
                             [-0.0182, -0.1006, 1.1187]], np.float32)


def hlg_to_sdr(rgb: np.ndarray, exposure: float = 3.0) -> np.ndarray:
    """Tone-map HLG / BT.2020 RGB in [0, 1] to 8-bit sRGB / BT.709.

    Steps: inverse HLG OETF -> OOTF (system gamma 1.2) -> exposure ->
    BT.2020->709 gamut -> Reinhard highlight roll-off on luminance -> sRGB OETF.
    Without this, HDR iPhone footage decodes washed out and overexposed.
    """
    a, b, c = 0.17883277, 0.28466892, 0.55991073
    e = rgb.astype(np.float32)
    lin = np.where(e <= 0.5, e ** 2 / 3, (np.exp((e - c) / a) + b) / 12)
    ys = lin @ np.float32([0.2627, 0.6780, 0.0593])
    x = np.clip((lin * ys[..., None] ** 0.2 * exposure) @ _BT2020_TO_BT709.T, 0, None)
    lum = x @ np.float32([0.2126, 0.7152, 0.0722])
    white = max(exposure, 1.0)
    x *= ((1 + lum / white ** 2) / (1 + lum))[..., None]
    x = np.clip(x, 0, 1)
    srgb = np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)
    return (srgb * 255 + 0.5).astype(np.uint8)


def iter_frames(video: Path, size: Size, step: int = 1, max_frames: int | None = None,
                hdr_exposure: float = 3.0):
    """Yield every `step`-th frame as RGB uint8 at `size`, decoded by ffmpeg.

    HLG (HDR) clips are decoded at 16 bits and tone-mapped to SDR.
    """
    w, h = size
    hdr = video_info(video)["hdr"]
    vf = f"select='not(mod(n\\,{step}))',scale={w}:{h}:flags=area"
    if hdr:
        vf += ":in_color_matrix=bt2020:in_range=tv:out_range=pc"
    cmd = [ffmpeg_exe(), "-v", "error", "-i", str(video), "-vf", vf, "-fps_mode", "passthrough",
           *(["-frames:v", str(max_frames)] if max_frames else []),
           "-pix_fmt", "rgb48le" if hdr else "rgb24", "-f", "rawvideo", "-"]
    dtype, nbytes = (np.uint16, w * h * 6) if hdr else (np.uint8, w * h * 3)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    try:
        while buf := proc.stdout.read(nbytes):
            frame = np.frombuffer(buf, dtype).reshape(h, w, 3)
            yield hlg_to_sdr(frame / 65535.0, hdr_exposure) if hdr else frame.copy()
    finally:
        proc.stdout.close()
        proc.wait()


# ----------------------------------------------------------------------------
# Frames
# ----------------------------------------------------------------------------
class Stabilizer:
    """Registers frames to a reference via ORB + MAGSAC homography.

    Moving people are rejected as RANSAC outliers. The output is zoomed in by
    `crop` per side so warped borders stay out of frame. The first frame passed
    in becomes the reference.
    """

    def __init__(self, size: Size, crop: float = 0.04, n_features: int = 4000):
        w, h = size
        cx, cy = crop * w, crop * h
        # Map the central (1 - 2*crop) window back to the full frame.
        self.zoom = np.array([[w / (w - 2 * cx), 0, 0], [0, h / (h - 2 * cy), 0], [0, 0, 1]]) \
            @ np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]])
        self.size = size
        self.orb = cv2.ORB_create(n_features)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.ref = None

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        kp, des = self.orb.detectAndCompute(cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY), None)
        if self.ref is None:
            self.ref = (kp, des)
            H = np.eye(3)
        else:
            pairs = self.matcher.knnMatch(des, self.ref[1], k=2)
            matches = [a for a, b in pairs if a.distance < 0.75 * b.distance]  # Lowe ratio test
            src = np.float32([kp[m.queryIdx].pt for m in matches])
            dst = np.float32([self.ref[0][m.trainIdx].pt for m in matches])
            H, _ = cv2.findHomography(src, dst, cv2.USAC_MAGSAC, 2.0,
                                      maxIters=5000, confidence=0.999)
            H = np.eye(3) if H is None else H
        return cv2.warpPerspective(frame, self.zoom @ H, self.size,
                                   flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def extract_frames(video: Path, out_dir: Path, cfg: PrepConfig) -> list[Path]:
    """Save every k-th frame (k = src_fps / cfg.fps) at cfg.size as RGB PNGs,
    tone-mapped if HDR and optionally stabilized to the first saved frame."""
    existing = list_frames(out_dir)
    if existing and not cfg.overwrite:
        return existing
    for p in existing:
        p.unlink()

    step = max(1, round(video_info(video)["fps"] / cfg.fps))
    stab = Stabilizer(cfg.size, cfg.stab_crop) if cfg.stabilize else None
    paths = []
    for i, frame in enumerate(iter_frames(video, cfg.size, step, cfg.max_frames, cfg.hdr_exposure)):
        if stab is not None:
            frame = stab(frame)
        paths.append(write_rgb(out_dir / f"frame_{i:05d}.png", frame))
    return paths


# ----------------------------------------------------------------------------
# Zone mask
# ----------------------------------------------------------------------------
def polygon_mask(polygon: list[tuple[float, float]], size: Size) -> np.ndarray:
    """Normalized polygon -> uint8 {0, 255} mask of shape (H, W)."""
    w, h = size
    pts = np.round(np.asarray(polygon, np.float32) * [w - 1, h - 1]).astype(np.int32)
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [pts], 255)
    return mask


def make_zone_mask(clip: ClipConfig, size: Size) -> np.ndarray:
    if clip.zone_mask_png is not None:
        m = cv2.imread(str(clip.zone_mask_png), cv2.IMREAD_GRAYSCALE)
        m = cv2.resize(m, size, interpolation=cv2.INTER_NEAREST)
        return np.where(m > 127, 255, 0).astype(np.uint8)
    if len(clip.zone_polygon) < 3:
        raise ValueError(f"{clip.name}: zone_polygon needs >= 3 points")
    return polygon_mask(clip.zone_polygon, size)


def boundary_band(mask: np.ndarray, px: int) -> np.ndarray:
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    return cv2.subtract(cv2.dilate(mask, k), cv2.erode(mask, k))


def overlay_mask(img: np.ndarray, mask: np.ndarray, color=(255, 0, 255),
                 alpha: float = 0.35) -> np.ndarray:
    """Tint the zone and draw its outline (for previews/figures)."""
    out = img.copy()
    m = mask > 0
    out[m] = ((1 - alpha) * out[m] + alpha * np.array(color)).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, color, 2)
    return out


# ----------------------------------------------------------------------------
# Background plate & foreground
# ----------------------------------------------------------------------------
def background_plate(frames: list[Path], n: int = 60) -> np.ndarray:
    """Per-pixel temporal median over evenly spaced frames (removes walkers)."""
    idx = np.linspace(0, len(frames) - 1, min(n, len(frames))).astype(int)
    stack = np.stack([read_rgb(frames[i]) for i in idx])
    return np.median(stack, axis=0).astype(np.uint8)


def foreground_mask(frame: np.ndarray, plate: np.ndarray, thresh: int = 30,
                    open_k: int = 3, close_k: int = 9) -> np.ndarray:
    """Cheap person mask via plate differencing. Swap for SAM 2 later."""
    diff = cv2.absdiff(cv2.GaussianBlur(frame, (5, 5), 0),
                       cv2.GaussianBlur(plate, (5, 5), 0)).max(axis=2)
    fg = np.where(diff > thresh, 255, 0).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((open_k, open_k), np.uint8))
    return cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((close_k, close_k), np.uint8))


def largest_blob(mask: np.ndarray) -> np.ndarray:
    """Keep only the largest connected component (the main subject)."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return np.zeros_like(mask)
    keep = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    return np.where(labels == keep, 255, 0).astype(np.uint8)


# ----------------------------------------------------------------------------
# Frame scoring & selection
# ----------------------------------------------------------------------------
def score_frames(frames: list[Path], plate: np.ndarray, zone: np.ndarray,
                 thresh: int = 30, boundary_px: int = 15) -> list[dict]:
    """Per-frame stats of the main foreground blob relative to the zone."""
    band = boundary_band(zone, boundary_px) > 0
    z = zone > 0
    scores = []
    for i, p in enumerate(frames):
        fg = largest_blob(foreground_mask(read_rgb(p), plate, thresh)) > 0
        area = int(fg.sum())
        inside = int((fg & z).sum())
        scores.append(dict(index=i, area=area, inside=inside,
                           inside_frac=inside / area if area else 0.0,
                           boundary=int((fg & band).sum())))
    return scores


def select_representative(scores: list[dict], frame_px: int,
                          min_area_frac: float = 0.002) -> dict[str, int]:
    """Pick one frame per role: empty, inside, crossing, outside.

    A frame "has a person" if its foreground area exceeds `min_area_frac`
    of the image. Roles with no qualifying frame are omitted.
    """
    min_area = min_area_frac * frame_px
    people = [s for s in scores if s["area"] >= min_area]
    pick = lambda cands, key: max(cands, key=key)["index"] if cands else None

    roles = {
        "empty": min(scores, key=lambda s: s["area"])["index"],
        "inside": pick([s for s in people if s["inside_frac"] > 0.9], lambda s: s["inside"]),
        "crossing": pick([s for s in people if 0.2 < s["inside_frac"] < 0.8], lambda s: s["boundary"]),
        "outside": pick([s for s in people if s["inside_frac"] < 0.05], lambda s: s["area"]),
    }
    return {k: v for k, v in roles.items() if v is not None}


# ----------------------------------------------------------------------------
# Conditioning maps
# ----------------------------------------------------------------------------
def canny_map(img: np.ndarray, lo: int = 100, hi: int = 200) -> np.ndarray:
    """3-channel Canny edge map (the format ControlNet expects)."""
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), (3, 3), 0)
    return cv2.cvtColor(cv2.Canny(gray, lo, hi), cv2.COLOR_GRAY2RGB)


def resolve_device(device: str = "auto") -> str:
    if device != "auto":
        return device
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class DepthEstimator:
    """Monocular depth via a HuggingFace depth-estimation model (lazy-loaded).

    Returns a uint8 (H, W) relative depth map, near = bright, normalized
    per image (the convention SD depth ControlNets expect).
    """

    def __init__(self, model: str, device: str = "auto"):
        self.model, self.device, self._pipe = model, resolve_device(device), None

    def __call__(self, img: np.ndarray) -> np.ndarray:
        if self._pipe is None:
            from transformers import pipeline
            self._pipe = pipeline("depth-estimation", model=self.model, device=self.device)
        from PIL import Image
        d = self._pipe(Image.fromarray(img))["predicted_depth"].squeeze().float().cpu().numpy()
        d = cv2.resize(d, img.shape[1::-1], interpolation=cv2.INTER_CUBIC)
        d = (d - d.min()) / (d.max() - d.min() + 1e-8)
        return (d * 255).astype(np.uint8)


def make_conditioning(images: dict[str, np.ndarray], cfg: PrepConfig, clip: str,
                      depth: DepthEstimator | None = None) -> dict[str, dict[str, Path]]:
    """Write depth + canny maps for {stem: image}. Returns {stem: {kind: path}}."""
    out = {}
    for stem, img in images.items():
        paths = {"canny": write_rgb(cfg.cond_dir(clip, "canny") / f"{stem}.png",
                                    canny_map(img, *cfg.canny))}
        if depth is not None:
            paths["depth"] = write_rgb(cfg.cond_dir(clip, "depth") / f"{stem}.png", depth(img))
        out[stem] = paths
    return out


# ----------------------------------------------------------------------------
# Manifest
# ----------------------------------------------------------------------------
def _jsonable(x):
    if isinstance(x, Path):
        return x.as_posix()
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    return x


def save_manifest(cfg: PrepConfig, clips: dict[str, dict]) -> Path:
    """Write data/manifest.json with paths relative to the repo root."""
    def rel(x):
        if isinstance(x, Path):
            try:
                return x.resolve().relative_to(cfg.root.resolve())
            except ValueError:
                return x
        if isinstance(x, dict):
            return {k: rel(v) for k, v in x.items()}
        if isinstance(x, list):
            return [rel(v) for v in x]
        return x

    conf = {k: v for k, v in asdict(cfg).items() if k not in ("root", "overwrite")}
    path = cfg.manifest_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable({"config": conf, "clips": rel(clips)}), indent=2))
    return path


def load_manifest(root: Path = Path(".")) -> dict:
    return json.loads((root / "data/manifest.json").read_text())
