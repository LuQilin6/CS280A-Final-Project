"""Fantasy-world transplant: generate the zone once, then composite real people into it.

Because the camera is fixed, the other world only has to be generated **once**,
from the clean background plate:

1. ``WorldGenerator`` inpaints the zone of the plate with Stable Diffusion,
   guided by a depth ControlNet on the plate's depth map, so the real floor and
   arch lines carry on into the generated world. Outside the zone the plate is
   kept untouched.
2. ``composite_into_world`` builds each video frame: real frame outside the
   zone, generated world inside it, and the real person pasted on top (mask
   from plate differencing), color-matched toward the world's light.

Step 1 needs a GPU (run it on Colab, see notebooks/02_colab_gpu.ipynb).
Step 2 is plain NumPy/OpenCV and runs anywhere, fast enough for video.
"""
from __future__ import annotations

import cv2
import numpy as np

from src import data_prep as dp
from src.stylize import feathered

WORLD_PROMPTS = {
    "medieval": ("a medieval fantasy kingdom courtyard seen through a grand stone gate, castle towers, "
                 "banners, glowing lanterns, cobblestone ground, golden hour, epic fantasy concept art, "
                 "highly detailed"),
    "forest": ("an enchanted ancient forest glade, giant glowing mushrooms, fireflies, mossy stone path, "
               "volumetric light rays, magical atmosphere, fantasy concept art, highly detailed"),
    "underwater": ("a sunken underwater city, coral covered ruins, schools of fish, light rays from the "
                   "surface, blue green water, fantasy concept art, highly detailed"),
    "alien": ("an alien planet landscape, bioluminescent plants, two moons in a purple sky, strange rock "
              "arches, science fiction concept art, highly detailed"),
}
WORLD_NEGATIVE = ("blurry, low quality, distorted, text, watermark, signature, people, person, "
                  "modern buildings, glass facade")

MODELS = {
    # name: (base pipeline id, depth ControlNet id, default work size (W, H))
    "sd15": ("stable-diffusion-v1-5/stable-diffusion-v1-5", "lllyasviel/control_v11f1p_sd15_depth",
             (768, 432)),
    "sdxl": ("stabilityai/stable-diffusion-xl-base-1.0", "diffusers/controlnet-depth-sdxl-1.0",
             (1024, 576)),
}


# ----------------------------------------------------------------------------
# Step 1: generate the world (GPU)
# ----------------------------------------------------------------------------
class WorldGenerator:
    """Depth-ControlNet inpainting of the zone (lazy-loaded).

    ``model`` is "sd15" (fits a free Colab T4) or "sdxl" (better, wants an L4/A100).
    fp16 on CUDA; fp32 elsewhere (fp16 gives black images on Apple MPS).
    """

    def __init__(self, model: str = "sd15", device: str = "auto"):
        if model not in MODELS:
            raise ValueError(f"model must be one of {list(MODELS)}")
        self.model = model
        self.base, self.controlnet_id, self.work_size = MODELS[model]
        self.device = dp.resolve_device(device)
        self._pipe = None

    def _load(self):
        import torch
        from diffusers import ControlNetModel, DPMSolverMultistepScheduler
        fp16 = self.device == "cuda"
        dtype = torch.float16 if fp16 else torch.float32
        kw = dict(torch_dtype=dtype, variant="fp16")
        try:
            cn = ControlNetModel.from_pretrained(self.controlnet_id, **kw)
        except (OSError, ValueError):  # no fp16 variant files in that repo
            cn = ControlNetModel.from_pretrained(self.controlnet_id, torch_dtype=dtype)
        if self.model == "sd15":
            from diffusers import StableDiffusionControlNetInpaintPipeline as Pipe
            pipe = Pipe.from_pretrained(self.base, controlnet=cn, safety_checker=None,
                                        requires_safety_checker=False, **kw)
        else:
            from diffusers import AutoencoderKL
            from diffusers import StableDiffusionXLControlNetInpaintPipeline as Pipe
            # The stock SDXL VAE overflows in fp16; this drop-in fix does not.
            vae = AutoencoderKL.from_pretrained("madebyollin/sdxl-vae-fp16-fix", torch_dtype=dtype)
            pipe = Pipe.from_pretrained(self.base, controlnet=cn, vae=vae, **kw)
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
        pipe.set_progress_bar_config(disable=True)
        if self.device == "cuda" and self.model == "sdxl":
            pipe.enable_model_cpu_offload()  # fits SDXL + ControlNet on a 16 GB T4
        else:
            pipe.enable_attention_slicing()
            pipe = pipe.to(self.device)
        self._pipe = pipe

    def __call__(self, plate: np.ndarray, depth: np.ndarray, zone: np.ndarray,
                 prompt: str, negative: str = WORLD_NEGATIVE, seed: int = 0, steps: int = 30,
                 guidance: float = 7.5, control_scale: float = 0.7, grow_px: int = 16,
                 work_size: dp.Size | None = None) -> np.ndarray:
        """Return the plate with the zone replaced by the generated world (RGB uint8, plate size).

        ``control_scale`` trades geometry fidelity (high) for freedom to invent (low).
        ``grow_px`` widens the inpainted area a little so the seam falls inside generated pixels.
        """
        import torch
        from PIL import Image
        if self._pipe is None:
            self._load()
        h, w = plate.shape[:2]
        ws = work_size or self.work_size
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow_px + 1,) * 2)
        mask = cv2.dilate((zone > 0).astype(np.uint8) * 255, k)
        out = self._pipe(
            prompt=prompt, negative_prompt=negative,
            image=Image.fromarray(cv2.resize(plate, ws, interpolation=cv2.INTER_AREA)),
            mask_image=Image.fromarray(cv2.resize(mask, ws, interpolation=cv2.INTER_NEAREST)),
            control_image=Image.fromarray(cv2.resize(depth, ws, interpolation=cv2.INTER_AREA)),
            strength=1.0, num_inference_steps=steps, guidance_scale=guidance,
            controlnet_conditioning_scale=control_scale, width=ws[0], height=ws[1],
            generator=torch.Generator("cpu").manual_seed(seed)).images[0]
        world = cv2.resize(np.asarray(out), (w, h), interpolation=cv2.INTER_CUBIC)
        a = feathered(mask, 8)[..., None]  # keep the real plate exactly outside the zone
        return (a * world + (1 - a) * plate + 0.5).astype(np.uint8)


# ----------------------------------------------------------------------------
# Step 2: composite real people into the world (CPU, per frame)
# ----------------------------------------------------------------------------
def person_alpha(frame: np.ndarray, plate: np.ndarray, thresh: int = 30,
                 min_area: int = 150, soften_px: float = 1.5) -> np.ndarray:
    """Soft person matte from plate differencing (float [0, 1]). Swap for SAM 2 later."""
    fg = dp.foreground_mask(frame, plate, thresh)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_area]  # drop speckle
    fg = np.isin(labels, keep).astype(np.uint8) * 255
    return feathered(fg, soften_px)


def match_color(src: np.ndarray, ref: np.ndarray, src_mask: np.ndarray,
                ref_mask: np.ndarray) -> np.ndarray:
    """Reinhard color transfer in Lab: move src's masked stats toward ref's masked stats."""
    s = cv2.cvtColor(src, cv2.COLOR_RGB2LAB).astype(np.float32)
    r = cv2.cvtColor(ref, cv2.COLOR_RGB2LAB).astype(np.float32)
    sm, rm = src_mask > 0.5, ref_mask > 0.5
    if sm.sum() < 20 or rm.sum() < 20:
        return src.copy()
    s_mu, s_sd = s[sm].mean(0), s[sm].std(0) + 1e-6
    r_mu, r_sd = r[rm].mean(0), r[rm].std(0) + 1e-6
    # Keep most of the person's own contrast so they don't look painted over.
    scale = np.clip(r_sd / s_sd, 0.6, 1.4)
    out = (s - s_mu) * scale + r_mu
    return cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)


def composite_into_world(frame: np.ndarray, plate: np.ndarray, world: np.ndarray,
                         zone: np.ndarray, harmonize: float = 0.6, zone_feather: float = 24,
                         person_thresh: int = 30) -> np.ndarray:
    """One output frame: real outside the zone, world inside, real person on top.

    ``harmonize`` in [0, 1] is how strongly people inside the zone take on the
    world's colors (0 = untouched, 1 = full color transfer).
    """
    za = feathered(zone, zone_feather)
    pa = person_alpha(frame, plate, person_thresh)
    tinted = match_color(frame, world, pa * za, za)
    person = (harmonize * tinted.astype(np.float32) + (1 - harmonize) * frame).astype(np.float32)
    pa3, za3 = pa[..., None], za[..., None]
    inside = pa3 * person + (1 - pa3) * world
    return (za3 * inside + (1 - za3) * frame + 0.5).astype(np.uint8)
