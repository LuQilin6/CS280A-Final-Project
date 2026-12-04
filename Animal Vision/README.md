# Animal Vision

Modular approximation of how a dog, brown rat and honey bee (compared with a human reference)
might see a scene, built from published eye parameters. **Not** the animal's subjective experience.

Requires Python 3.10+ and `ffmpeg`/`ffprobe` on the PATH (`brew install ffmpeg`).

## Quick start

```bash
pip install -e ".[dev]"
pytest

# one image or clip, one animal. --camera names a file in configs/cameras
animal-vision run clip.mov --animal dog --camera iphone17pro_24mm --view crop --compare --out outputs/dog.mp4
animal-vision run clip.mov --animal brown_rat --view full --show-binocular --max-frames 1 --out outputs/rat_full.png
animal-vision run clip.mov --animal honey_bee --compound-mode smooth --out outputs/bee.mp4

# animate between animals (sequential = one feature at a time, simultaneous = all together)
animal-vision transition clip.mov --animals human,dog,brown_rat,honey_bee --mode sequential --out outputs/transition.mp4

# a clip where you lowered the camera by hand: features change one at a time AS the camera descends.
# --keyframes = clip times (s) when the camera reaches each animal's height (your estimate)
animal-vision descent descent.mov --camera iphone17pro_13mm --animals human,dog,brown_rat \
    --keyframes 3,15,21 --view full --compare --out outputs/descent.mp4
```

Useful flags: `--disable acuity,overlay`, `--save-stages DIR`, `--uv missing|color_prior`,
`--view full|crop`, `--playback` (retime by flicker-fusion ratio), `--exposure auto|<EV>`,
`--stride 2` (halve the frame rate of a 60 fps clip), `--max-long-side N`.

## Pipeline (same modules for every species)

`projection -> receptors -> acuity | compound_eye -> display -> overlay`

| Module | File | Model |
|---|---|---|
| projection | `geometry/fov.py`, `projection.py` | perspective image -> azimuth/elevation grid. Only the observed region is processed, at a resolution chosen from the animal's acuity (never above the source's) |
| receptors | `spectral/receptors.py`, `color.py` | Govardovskii A1 template from peak nm, Gaussian RGB primaries, white-normalised matrix |
| uv | `spectral/uv.py` | `missing` (default, never treated as zero) or artistic `color_prior` |
| acuity | `spatial/acuity.py` | Gaussian PSF from CPD with an MTF criterion; horizontal-band variation; normalised convolution |
| compound_eye | `spatial/compound_eye.py` | Gaussian acceptance + hexagonal lattice sampling, `hex` or `smooth` rendering; acceptance angle derived from acuity |
| display | `spectral/color.py` | false-colour basis from the profile (grey stays grey) |
| temporal | `temporal/response.py` | illustrative playback = human FFF / animal FFF |
| transitions | `transitions/*.py` | log/linear interpolation of continuous parameters; colour and eye structure blended in display light, not interpolated |

Output views: `crop` = the observed region at the source's angular scale (for side-by-side),
`full` = the animal's whole field of view: the observed image, a BLACK border = inside the animal's
FOV but not captured by the camera (its width is the FOV difference), dark grey = the animal's blind area.

Add a species = add `configs/animals/<name>.yaml`; add a lens = `configs/cameras/<name>.yaml`.
`null` means unknown: a module that needs it fails with a clear error, or falls back and writes a note
(e.g. the bee's unknown total FOV).

## Biological vs assumed

Every profile lists field-level provenance (`reported` / `derived` / `assumed`).
Assumed: vertical FOV, band acuity falloff, display basis, MTF criterion, resolution choices, and the
camera FOV (`configs/cameras`, derived from focal length, **not calibrated**).
Source PDFs are printouts of seelikeanimals.com (secondary source); see `known_document_issues` in the profiles.

## Known limits

* A perspective video only observes its own FOV; the animal's wider FOV is shown as an empty region.
* Resolution is bounded by the source. Acuity above the source's Nyquist limit cannot be shown.
* UV cannot be recovered from RGB. Rat output without UV is greyscale; the bee's UV channel is missing
  and shown as zero in the false-colour display only.
* The bee is "bee-lite": hex sampling and blur only. No flight, UV, polarization, non-uniform lattice,
  or localized high-acuity patch.
* HDR (HLG) input is converted with a simple tone mapping and an automatic per-clip exposure. Shoot SDR
  with locked exposure and white balance where possible.
* Transition intermediate states are artistic, not real animal vision; a transition on one clip does
  not change the camera height.
* Not implemented: foveal/patch acuity distributions, low-light model, binocular rendering, polarization,
  360 / equirectangular input, novel-view synthesis, calibration from a grey card.
