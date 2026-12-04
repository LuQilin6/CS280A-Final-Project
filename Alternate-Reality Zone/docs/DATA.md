# Data Guide

How the data-preparation stage works, where every file lives, and how to use the outputs in your own part of the pipeline.

**Owner:** Xiaotian Gu (Data Collection & Preprocessing)
**Code:** `src/data_prep.py` (logic), `src/zone_picker.py` (interactive zone tool), `notebooks/01_data_prep.ipynb` (driver)

---

## TL;DR for teammates

```python
import sys; sys.path.insert(0, "<repo root>")
from pathlib import Path
from src import data_prep as dp

ROOT = Path("<repo root>")
m    = dp.load_manifest(ROOT)
clip = m["clips"]["gateway_walk3"]          # best clip for Check-in 1

sel   = Path(clip["selected"]["crossing"])                    # data/frames/gateway_walk3/frame_00124.png
stem  = sel.stem                                              # "frame_00124"
img   = dp.read_rgb(ROOT / "data/selected/gateway_walk3" / f"crossing_{sel.name}")  # committed copy, (576, 1024, 3) RGB
zone  = dp.read_rgb(ROOT / clip["zone_mask"])[..., 0] > 0     # (576, 1024) bool, True = other world
plate = dp.read_rgb(ROOT / clip["plate"])                     # clean background, no people

depth = dp.read_rgb(ROOT / clip["conditioning"][stem]["depth"])
canny = dp.read_rgb(ROOT / clip["conditioning"][stem]["canny"])
```

Every image (frames, masks, plates, depth and Canny maps) is the **same size (1024x576) and pixel-aligned**, so you can combine them directly with no resizing or offsets.

**No need to run anything for Check-in 1.** The zone masks, plates, selected stills, depth/Canny maps and the manifest are all committed to git, so `git pull` gives you everything above. You only need to run the notebook if you want the full frame sequence (`data/frames/`, for video work) or need to change the data (see [What's in git](#whats-in-git)).

---

## Pipeline overview

`notebooks/01_data_prep.ipynb` runs these steps top to bottom. Each step is cached on disk, so re-running is cheap.

| Step | What it does | Output |
| --- | --- | --- |
| 1. Extract frames | Decodes the video with ffmpeg, keeps every 3rd frame (30 → 10 fps), resizes to 1024x576, **tone-maps iPhone HDR to SDR**, and **stabilizes** each frame to frame 0 | `data/frames/<clip>/` |
| 2a. Pick zone (optional) | Interactive click-and-drag polygon editor | polygon to paste into Config |
| 2. Zone mask | Fills the configured polygon to make a binary mask | `data/masks/<clip>_zone.png` |
| 3. Background plate | Per-pixel temporal median over 60 frames, which removes the people walking through | `data/plates/<clip>.png` |
| 4. Select frames | Finds the people by comparing each frame with the plate, then picks one frame for each role | `data/selected/<clip>/` |
| 5. Conditioning | Depth (Depth Anything V2 Small) and Canny edges for the selected frames and the plate | `data/conditioning/<clip>/` |
| 6. Figures + manifest | Contact sheet per clip and a JSON index of every output | `outputs/figures/`, `data/manifest.json` |

---

## Where everything is stored

| Path | Contents | Format | In git? | Used by |
| --- | --- | --- | --- | --- |
| `data/raw/videos/<clip>.MOV` | Original iPhone footage | 1920x1080, 30 fps, HEVC 10-bit **HDR (HLG / BT.2020)** | No (share via Drive) | Data prep only |
| `data/frames/<clip>/frame_XXXXX.png` | Every extracted frame | 1024x576 RGB PNG, 10 fps, stabilized | No (341 MB, regenerate) | Video work in Phase 4 |
| `data/masks/<clip>_zone.png` | Fixed portal zone | 1024x576 grayscale, **255 = inside zone**, 0 = outside | **Yes** | Compositing (M3), stylization (M2), eval (M4) |
| `data/plates/<clip>.png` | Clean background with no people | 1024x576 RGB PNG | **Yes** | M2 (stylize the background once), M3 (compositing/debugging) |
| `data/selected/<clip>/<role>_frame_XXXXX.png` | Representative stills, with the role in the name | Copies of the matching frames | **Yes** | M2 (stills to stylize), M3 (crossing test), M4 (metrics) |
| `data/conditioning/<clip>/depth/<stem>.png` | Monocular depth | 1024x576, 3-channel uint8, **near = bright**, normalized per image | **Yes** | M2 (depth ControlNet) |
| `data/conditioning/<clip>/canny/<stem>.png` | Canny edges | 1024x576, 3-channel uint8, white edges on black | **Yes** | M2 (Canny ControlNet), M4 (edge SSIM) |
| `data/manifest.json` | Index of every path above, plus the config used | JSON, paths relative to the repo root | **Yes** | Everyone |
| `outputs/figures/data_prep_<clip>.png` | Contact sheet: frame / zone / depth / Canny for each role and the plate | PNG | No (regenerate) | Proposal v2 figures |

### What's in git

| | Committed (just `git pull`) | Not committed |
| --- | --- | --- |
| **Files** | `data/masks/`, `data/plates/`, `data/selected/`, `data/conditioning/`, `data/manifest.json` (~14 MB total) | `data/raw/` (Drive), `data/frames/`, `outputs/` |
| **Enough for** | Everything in Check-in 1: stylizing stills, compositing, metrics | Video work, or changing the zone or settings |

The manifest's `frames_dir` points to `data/frames/<clip>`, which won't exist until you run the notebook. Every **selected** frame path in the manifest also points into `data/frames/`. If you haven't run the notebook, use the committed copy instead: `data/selected/<clip>/<role>_<frame name>`.

```python
# Works on a fresh clone, no notebook run needed
sel = Path(clip["selected"]["crossing"])                          # data/frames/gateway_walk3/frame_00124.png
img = dp.read_rgb(ROOT / "data/selected/gateway_walk3" / f"crossing_{sel.name}")
```

`<stem>` is the source image name without `.png`: either `frame_XXXXX` for a selected frame or `plate` for the background plate.

### Selected-frame roles

The notebook scores each frame by the **largest moving blob** (the main person), found by thresholding the difference from the plate.

| Role | Meaning | Rule |
| --- | --- | --- |
| `empty` | No person (or as close as the clip gets) | Smallest foreground blob |
| `inside` | A person fully inside the zone | > 90% of the blob inside the zone; pick the largest |
| `crossing` | A person straddling the zone boundary | 20–80% inside; pick the most overlap with the boundary |
| `outside` | A person clearly outside the zone | < 5% inside; pick the largest |

A role is left out if no frame qualifies (e.g. `walk2` has no `inside` frame). You can override any pick in the Config cell with `selected_frames={"crossing": 124}`.

### Current clips

| Clip | Length | Frames @10 fps | Notes |
| --- | --- | --- | --- |
| `gateway_walk1` | 10.7 s | 107 | Wide shot, crowd in the background; auto-picks are noisy |
| `gateway_walk2` | 6.1 s | 61 | Two to three people; no fully-inside frame |
| `gateway_walk3` | 21.5 s | 215 | **One person, clean crossings. Use this one for Check-in 1** |

The actual picks for each clip are in `data/manifest.json` under `clips.<clip>.selected`.

---

## `manifest.json` schema

```jsonc
{
  "config": {                       // PrepConfig used for this run
    "size": [1024, 576], "fps": 10, "stabilize": true, "stab_crop": 0.04,
    "hdr_exposure": 3.0, "canny": [100, 200],
    "depth_model": "depth-anything/Depth-Anything-V2-Small-hf", ...
  },
  "clips": {
    "gateway_walk3": {
      "video": "data/raw/videos/gateway_walk3.MOV",
      "zone_polygon": [[x, y], ...],          // normalized [0, 1] corners
      "num_frames": 215,
      "frames_dir": "data/frames/gateway_walk3",
      "zone_mask": "data/masks/gateway_walk3_zone.png",
      "plate": "data/plates/gateway_walk3.png",
      "selected": { "empty": "data/frames/.../frame_00003.png", "inside": ..., "crossing": ..., "outside": ... },
      "conditioning": {
        "frame_00124": { "canny": "data/conditioning/.../canny/frame_00124.png",
                         "depth": "data/conditioning/.../depth/frame_00124.png" },
        "plate":       { "canny": ..., "depth": ... }
      }
    }
  }
}
```

Always look paths up in the manifest rather than hard-coding frame numbers, since the picks change whenever someone edits the zone.

---

## Conventions to know

**Coordinate space.** All derived data lives in the **stabilized 1024x576 frame space**, not the raw video's. Stabilization aligns every frame to frame 0 and zooms in 4% on each side to hide the warped borders. A pixel position in a frame, the mask, the plate and the maps means the same thing, but it doesn't map 1:1 onto the raw `.MOV`.

**Time.** Frame `frame_XXXXX` is at time `XXXXX / 10` seconds, which is source frame `XXXXX * 3` of the 30 fps video.

**Zone polygon.** Corners are normalized `(x, y)` in `[0, 1]`, origin at the top left, so the polygon doesn't depend on resolution. To change it, edit `zone_polygon` in the Config cell or use the picker in step 2a (below).

**The mask is a 2D region of the picture.** Anything that *appears* inside it on screen is "in the other world", including a person walking in front of the opening. Depth-aware masking is a possible Phase 5 improvement.

**Color.** The raw clips are HDR. OpenCV (`cv2.VideoCapture`) decodes them washed out and overexposed, so **always use `dp.iter_frames` or the extracted PNGs**, never raw OpenCV, if you read the video yourself. Brightness is controlled by `hdr_exposure` (3.0 was tuned against Apple's own rendering).

**Depth.** Values are relative, not metric, normalized to 0–255 in each image separately, with near = bright, which is the convention SD depth ControlNets expect. Don't compare absolute depth values across frames.

---

## Configuration reference

Set in the notebook's Config cell. Defaults are in `PrepConfig` / `ClipConfig` in `src/data_prep.py`.

| Setting | Default | Effect |
| --- | --- | --- |
| `size` | `(1024, 576)` | Working resolution (W, H); keep multiples of 64 for SD/FLUX |
| `fps` | `10` | Extraction rate |
| `max_frames` | `None` | Cap frames per clip (for quick tests) |
| `stabilize` | `True` | Align frames to frame 0 (ORB features + MAGSAC homography) |
| `stab_crop` | `0.04` | Zoom-in fraction per side that hides the warped borders |
| `hdr_exposure` | `3.0` | HDR → SDR brightness; higher = brighter |
| `canny` | `(100, 200)` | Canny low/high thresholds |
| `depth_model` | `depth-anything/Depth-Anything-V2-Small-hf` | Any HuggingFace depth-estimation model id |
| `device` | `"auto"` | `cuda` → `mps` → `cpu` |
| `plate_samples` | `60` | Frames used for the median plate |
| `fg_thresh` | `30` | Pixel difference from the plate that counts as foreground |
| `boundary_px` | `15` | Half-width of the zone-boundary band used to pick `crossing` |
| `overwrite` | `False` | Re-extract frames even if they exist |
| `ClipConfig.zone_polygon` | — | Zone corners (normalized) |
| `ClipConfig.zone_mask_png` | `None` | Use a hand-painted mask instead of the polygon |
| `ClipConfig.selected_frames` | `{}` | Manual role → frame-index overrides |
| `ALL_FRAMES` (notebook) | `False` | `True` computes depth/Canny for **every** frame (Phase 4) |
| `SHOW` (notebook) | `True` | `False` hides inline plots (figures are still saved) |

---

## Common tasks

### Regenerating the data
Only needed for the full frame sequence or the figures. Everything else is committed. To rebuild:
1. Put the `.MOV` files in `data/raw/videos/` (from the shared Drive).
2. `python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`
3. Open `notebooks/01_data_prep.ipynb`, select the `.venv` kernel, and click **Run All** (about 1–2 min on an M-series Mac; the first run also downloads the depth model).

### Changing the zone
1. In step 2a set `PICK_ZONE = True` and `PICK_CLIP = "<clip>"`, then run the cell.
2. **Click** to add a corner, **drag** a corner to move it, **right-click** a corner to delete it.
3. Run the next cell and paste the printed `zone_polygon=[...]` into the Config cell.
4. Run everything from step 2 onward. The mask, selections, maps and manifest all update.
5. **Commit them together:** `data/masks/`, `data/selected/`, `data/conditioning/`, `data/plates/` and `data/manifest.json`. They depend on each other; committing only some of them leaves the manifest pointing at files teammates don't have. Use `git add -A data/` so deleted stale picks are committed too.

If clicks don't register, restart the kernel (`ipympl` has to be loaded when the kernel starts).

### Adding a new clip
Add one entry to `clips` in the Config cell:
```python
dp.ClipConfig("sather_walk1", VIDEOS / "sather_walk1.MOV", zone_polygon=[...])
```
SDR and HDR videos are both handled automatically.

### Getting depth/Canny for every frame (video phase)
Set `ALL_FRAMES = True` and re-run step 5. Maps are written with the same `frame_XXXXX` names as the frames.

### Using the functions directly
| Function | Purpose |
| --- | --- |
| `iter_frames(video, size, step)` | Decode a video to RGB frames (handles HDR) |
| `extract_frames(video, out_dir, cfg)` | Decode, stabilize and save frames |
| `Stabilizer(size, crop)` | Callable that aligns frames to the first one it sees |
| `polygon_mask(polygon, size)` / `make_zone_mask(clip, size)` | Build the zone mask |
| `boundary_band(mask, px)` | Ring around the zone edge (useful for seam metrics) |
| `background_plate(frames, n)` | Temporal-median clean plate |
| `foreground_mask(frame, plate, thresh)` | Rough person mask by difference from the plate (a stand-in until SAM 2) |
| `largest_blob(mask)` | Keep the largest connected component |
| `canny_map(img, lo, hi)` | 3-channel Canny map |
| `DepthEstimator(model, device)(img)` | uint8 depth map |
| `overlay_mask(img, mask)` | Tinted preview of a mask |
| `read_rgb` / `write_rgb` | RGB image I/O (OpenCV is BGR internally) |
| `load_manifest(root)` | Read `data/manifest.json` |

---

## Known limitations

- **Handheld drift.** The clips weren't shot on a tripod. Stabilization removes most of the motion, but a few frames are still slightly misaligned, which shows up as speckle along the glass edges in `foreground_mask`. Re-filming on a tripod would fix this at the source.
- **Rough person masks.** `foreground_mask` picks up shadows and reflections in the glass, and it merges people who overlap. Use SAM 2 when an exact person mask matters.
- **Crowds.** `walk1` has many background walkers, so its automatic role picks are unreliable; pin frames manually if you use it.
- **Placeholder zones.** Zone polygons are set by hand and may change, so re-check the manifest after pulling.
