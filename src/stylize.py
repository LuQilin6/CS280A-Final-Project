"""Sketch-world stylization for the portal.

Two backends turn a real frame into a hand-drawn pencil look:

* ``pencil_sketch`` -- classical, no GPU. XDoG line art (extended
  Difference-of-Gaussians, Winnemoeller et al. 2012) plus tone hatching on a
  paper texture. Deterministic, and it runs in a fraction of a second per frame.
  A ``boil_seed`` jitters the lines and hatching slightly, so changing the
  seed every second frame ("on twos") gives hand-drawn line boil on purpose.
* ``DiffusionSketch`` -- Stable Diffusion 1.5 + Canny ControlNet img2img,
  reusing the Canny maps from data prep. Fits on an 8 GB Apple-silicon Mac.

``composite`` puts the stylized frame back inside the zone (hard, feathered,
or Laplacian-pyramid blend). Run ``python -m src.stylize --help`` for the demo.
"""
from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from src import data_prep as dp

PAPER_RGB = np.float32([246, 241, 228]) / 255   # warm off-white paper
GRAPHITE_RGB = np.float32([38, 38, 46]) / 255   # pencil line color


# ----------------------------------------------------------------------------
# Classical backend: XDoG pencil sketch
# ----------------------------------------------------------------------------
@dataclass
class SketchConfig:
    sigma: float = 0.9        # line scale (px); smaller = finer lines
    k: float = 1.6            # ratio of the two Gaussians
    tau: float = 0.985        # DoG sharpening; closer to 1 = fewer lines
    eps: float = -0.003       # edge threshold; lower = drop weak texture edges
    phi: float = 120.0        # line hardness
    hatch: bool = True        # tone shading with diagonal hatch strokes
    hatch_levels: tuple[float, ...] = (0.42, 0.26, 0.13)  # luminance cut-offs
    hatch_period: float = 6.0  # px between hatch strokes
    paper: bool = True        # paper grain + blotches
    boil_px: float = 1.2      # line-boil warp amplitude (px) when boil_seed is set


def _smooth_noise(h: int, w: int, cell: int, rng: np.random.Generator) -> np.ndarray:
    """Band-limited noise in roughly [-1, 1] with features about `cell` px wide."""
    small = rng.standard_normal((h // cell + 3, w // cell + 3)).astype(np.float32)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC) / 1.5


def _boil_warp(img: np.ndarray, seed: int, amp: float, cell: int = 28) -> np.ndarray:
    """Displace pixels by a smooth random field so each drawing differs slightly."""
    h, w = img.shape[:2]
    rng = np.random.default_rng(seed)
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    mx = gx + amp * _smooth_noise(h, w, cell, rng)
    my = gy + amp * _smooth_noise(h, w, cell, rng)
    return cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def xdog(gray: np.ndarray, cfg: SketchConfig = SketchConfig()) -> np.ndarray:
    """Extended Difference-of-Gaussians line art. Returns float [0, 1], 1 = paper."""
    g = gray.astype(np.float32) / 255
    g1 = cv2.GaussianBlur(g, (0, 0), cfg.sigma)
    g2 = cv2.GaussianBlur(g, (0, 0), cfg.sigma * cfg.k)
    d = g1 - cfg.tau * g2
    return np.clip(np.where(d >= cfg.eps, 1.0, 1.0 + np.tanh(cfg.phi * (d - cfg.eps))), 0, 1)


def hatching(gray: np.ndarray, cfg: SketchConfig, seed: int = 0) -> np.ndarray:
    """Pencil hatch strokes whose density follows image darkness. 1 = paper."""
    h, w = gray.shape
    rng = np.random.default_rng(seed + 1000)
    tone = cv2.GaussianBlur(gray.astype(np.float32) / 255, (0, 0), 2.5)
    gy, gx = np.mgrid[0:h, 0:w].astype(np.float32)
    out = np.ones((h, w), np.float32)
    angles = (np.pi / 4, -np.pi / 4, np.pi / 2.6)
    for level, ang in zip(cfg.hatch_levels, angles):
        wobble = 1.5 * _smooth_noise(h, w, 40, rng)                 # hand-drawn waviness
        phase = rng.uniform(0, 2 * np.pi)                            # changes with the seed
        coord = gx * np.cos(ang) + gy * np.sin(ang) + wobble
        stroke = np.cos(2 * np.pi * coord / cfg.hatch_period + phase)
        stroke = np.clip((stroke - 0.55) * 4, 0, 1)                  # thin lines
        pressure = np.clip((level - tone) / 0.12, 0, 1)              # fade in with darkness
        out *= 1 - 0.55 * stroke * pressure
    return out


def paper_texture(h: int, w: int, seed: int = 7) -> np.ndarray:
    """Multiplicative paper grain (~1.0 mean), fixed per clip so paper does not boil."""
    rng = np.random.default_rng(seed)
    grain = rng.standard_normal((h, w)).astype(np.float32)
    grain = cv2.GaussianBlur(grain, (0, 0), 0.7) * 0.035
    blotch = _smooth_noise(h, w, 90, rng) * 0.025
    return 1 + grain + blotch


def pencil_sketch(img: np.ndarray, cfg: SketchConfig = SketchConfig(),
                  boil_seed: int | None = None) -> np.ndarray:
    """RGB uint8 photo -> RGB uint8 pencil drawing on paper."""
    src = _boil_warp(img, boil_seed, cfg.boil_px) if boil_seed is not None else img
    gray = cv2.cvtColor(src, cv2.COLOR_RGB2GRAY)
    ink = xdog(gray, cfg)
    if cfg.hatch:
        ink = ink * hatching(gray, cfg, seed=boil_seed or 0)
    rgb = ink[..., None] * PAPER_RGB + (1 - ink[..., None]) * GRAPHITE_RGB
    if cfg.paper:
        rgb = rgb * paper_texture(*gray.shape)[..., None]
    return (np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)


# ----------------------------------------------------------------------------
# Diffusion backend: SD 1.5 + Canny ControlNet img2img
# ----------------------------------------------------------------------------
SKETCH_PROMPT = ("pencil sketch, hand-drawn black and white graphite line drawing, "
                 "rotoscoped animation frame, loose cross-hatching, white paper, comic illustration")
SKETCH_NEGATIVE = ("color, photo, photorealistic, 3d render, blurry, low contrast, "
                   "text, watermark, signature, deformed, extra limbs")


class DiffusionSketch:
    """SD 1.5 + Canny ControlNet img2img (lazy-loaded; fp16 on CUDA, fp32 on MPS / CPU).

    The init image keeps colors and layout; the Canny map pins the geometry.
    `strength` controls how far it moves from the photo (1.0 = ignore it).
    """

    def __init__(self, base: str = "stable-diffusion-v1-5/stable-diffusion-v1-5",
                 controlnet: str = "lllyasviel/control_v11p_sd15_canny", device: str = "auto",
                 fp16: bool | None = None):
        self.base, self.controlnet_id = base, controlnet
        self.device = dp.resolve_device(device)
        # fp16 overflows to NaN (black images) on Apple MPS, so default to fp32 there.
        self.fp16 = (self.device == "cuda") if fp16 is None else fp16
        self._pipe = None

    def _load(self):
        import torch
        from diffusers import (ControlNetModel, DPMSolverMultistepScheduler,
                               StableDiffusionControlNetImg2ImgPipeline)
        # Always fetch the smaller fp16 weight files; upcast them when running in fp32.
        dtype = torch.float16 if self.fp16 else torch.float32
        try:
            cn = ControlNetModel.from_pretrained(self.controlnet_id, torch_dtype=dtype, variant="fp16")
        except (OSError, ValueError):  # repo has no fp16 variant files
            cn = ControlNetModel.from_pretrained(self.controlnet_id, torch_dtype=dtype)
        pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
            self.base, controlnet=cn, torch_dtype=dtype, variant="fp16",
            safety_checker=None, requires_safety_checker=False)
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
        pipe.set_progress_bar_config(disable=True)
        pipe.enable_attention_slicing()  # keeps peak memory low on 8 GB machines
        self._pipe = pipe.to(self.device)

    def __call__(self, img: np.ndarray, canny: np.ndarray, prompt: str = SKETCH_PROMPT,
                 negative: str = SKETCH_NEGATIVE, strength: float = 0.8, steps: int = 20,
                 guidance: float = 7.0, control_scale: float = 1.0, seed: int = 0,
                 work_size: dp.Size = (768, 432)) -> np.ndarray:
        """RGB uint8 frame + its Canny map -> stylized RGB uint8 at the input size."""
        import torch
        from PIL import Image
        if self._pipe is None:
            self._load()
        h, w = img.shape[:2]
        init = Image.fromarray(cv2.resize(img, work_size, interpolation=cv2.INTER_AREA))
        ctrl = Image.fromarray(cv2.resize(canny, work_size, interpolation=cv2.INTER_NEAREST))
        out = self._pipe(prompt, negative_prompt=negative, image=init, control_image=ctrl,
                         strength=strength, num_inference_steps=steps, guidance_scale=guidance,
                         controlnet_conditioning_scale=control_scale,
                         generator=torch.Generator("cpu").manual_seed(seed)).images[0]
        return cv2.resize(np.asarray(out), (w, h), interpolation=cv2.INTER_CUBIC)


# ----------------------------------------------------------------------------
# Compositing into the zone
# ----------------------------------------------------------------------------
def feathered(mask: np.ndarray, px: float) -> np.ndarray:
    """Binary uint8 mask -> float [0, 1] alpha with a soft edge about `px` wide."""
    a = (mask > 0).astype(np.float32)
    return a if px <= 0 else cv2.GaussianBlur(a, (0, 0), px / 2)


def _laplacian_blend(a: np.ndarray, b: np.ndarray, alpha: np.ndarray, levels: int) -> np.ndarray:
    """Blend b over a with a Laplacian pyramid (Burt & Adelson 1983)."""
    ga, gb, gm = [a.astype(np.float32)], [b.astype(np.float32)], [alpha.astype(np.float32)]
    for _ in range(levels):
        ga.append(cv2.pyrDown(ga[-1]))
        gb.append(cv2.pyrDown(gb[-1]))
        gm.append(cv2.pyrDown(gm[-1]))

    def lap(g: list[np.ndarray], i: int) -> np.ndarray:
        return g[i] - cv2.pyrUp(g[i + 1], dstsize=g[i].shape[1::-1])

    m = gm[-1][..., None]
    out = m * gb[-1] + (1 - m) * ga[-1]
    for i in range(levels - 1, -1, -1):
        m = gm[i][..., None]
        out = cv2.pyrUp(out, dstsize=ga[i].shape[1::-1]) + m * lap(gb, i) + (1 - m) * lap(ga, i)
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def composite(real: np.ndarray, styl: np.ndarray, zone: np.ndarray,
              method: str = "soft", feather_px: float = 24, levels: int = 5) -> np.ndarray:
    """Put `styl` inside `zone` (uint8 mask, 255 = other world) over `real`."""
    if method == "hard":
        return np.where(zone[..., None] > 0, styl, real)
    if method == "soft":
        a = feathered(zone, feather_px)[..., None]
        return (a * styl + (1 - a) * real + 0.5).astype(np.uint8)
    if method == "pyramid":
        return _laplacian_blend(real, styl, feathered(zone, 2), levels)
    raise ValueError(f"unknown method {method!r}")


# ----------------------------------------------------------------------------
# Demo
# ----------------------------------------------------------------------------
def _label(img: np.ndarray, text: str) -> np.ndarray:
    out = img.copy()
    cv2.rectangle(out, (0, 0), (len(text) * 11 + 12, 26), (0, 0, 0), -1)
    cv2.putText(out, text, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def _grid(rows: list[list[np.ndarray]], scale: float = 0.5) -> np.ndarray:
    small = [[cv2.resize(t, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) for t in r]
             for r in rows]
    blank = np.zeros_like(small[0][0])
    width = max(len(r) for r in small)
    return np.vstack([np.hstack(r + [blank] * (width - len(r))) for r in small])


def load_stills(root: Path, clip: str) -> tuple[dict, np.ndarray, dict]:
    """Committed selected stills {role: (stem, rgb)}, the zone mask, and the clip entry."""
    entry = dp.load_manifest(root)["clips"][clip]
    stills = {}
    for role, path in entry["selected"].items():
        name = Path(path).name
        stills[role] = (Path(name).stem, dp.read_rgb(root / "data/selected" / clip / f"{role}_{name}"))
    zone = dp.read_rgb(root / entry["zone_mask"])[..., 0]
    return stills, zone, entry


def run_demo(root: Path, clip: str, backends: list[str], out_dir: Path, method: str,
             strength: float, steps: int, seed: int, boil_frames: int) -> None:
    stills, zone, entry = load_stills(root, clip)
    out_dir.mkdir(parents=True, exist_ok=True)
    sd = DiffusionSketch() if "sd" in backends else None
    rows = []
    for role, (stem, img) in stills.items():
        row = [_label(dp.overlay_mask(img, zone), f"{role}: original + zone")]
        for b in backends:
            t = time.time()
            if b == "xdog":
                full = pencil_sketch(img)
            else:
                canny = dp.read_rgb(root / entry["conditioning"][stem]["canny"])
                full = sd(img, canny, strength=strength, steps=steps, seed=seed)
            portal = composite(img, full, zone, method)
            print(f"{role:9s} {b:5s} {time.time() - t:6.1f}s")
            dp.write_rgb(out_dir / f"{role}_{b}_full.png", full)
            dp.write_rgb(out_dir / f"{role}_{b}_portal.png", portal)
            row += [_label(full, f"{b}: full frame"), _label(portal, f"{b}: portal ({method})")]
        rows.append(row)
    sheet = dp.write_rgb(out_dir / f"contact_{clip}.png", _grid(rows))
    print("contact sheet:", sheet)

    if boil_frames and "crossing" in stills:
        # Line boil on twos: a new drawing every 2nd frame, shown at 12 fps.
        import imageio.v2 as imageio
        img = stills["crossing"][1]
        frames = [composite(img, pencil_sketch(img, boil_seed=i // 2), zone, method)
                  for i in range(boil_frames)]
        gif = out_dir / f"boil_{clip}_crossing.gif"
        imageio.mimsave(gif, [cv2.resize(f, (640, 360), interpolation=cv2.INTER_AREA) for f in frames],
                        duration=1 / 12, loop=0)
        print("line-boil gif:", gif)


def main() -> None:
    ap = argparse.ArgumentParser(description="Stylize a clip's selected stills into the sketch world.")
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--clip", default="gateway_walk3")
    ap.add_argument("--backends", nargs="+", default=["xdog"], choices=["xdog", "sd"])
    ap.add_argument("--method", default="soft", choices=["hard", "soft", "pyramid"])
    ap.add_argument("--out", type=Path, default=None, help="default: outputs/stylize/<clip>")
    ap.add_argument("--strength", type=float, default=0.8, help="SD img2img strength")
    ap.add_argument("--steps", type=int, default=20, help="SD denoising steps")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--boil-frames", type=int, default=24, help="0 disables the line-boil GIF")
    a = ap.parse_args()
    run_demo(a.root, a.clip, a.backends, a.out or a.root / "outputs/stylize" / a.clip,
             a.method, a.strength, a.steps, a.seed, a.boil_frames)


if __name__ == "__main__":
    main()
