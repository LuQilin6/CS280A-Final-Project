# Alternate-Reality Zone

**CS 280A Final Project**

What if a small part of an ordinary place belonged to a different world?

This project produces a continuous video in which one region of a real scene becomes an **alternate-reality zone**. People who walk into the zone take on that world's look and return to normal when they leave, while everything outside the zone stays unchanged. The aim is for it to feel like two realities sharing one space, not a filter laid over the whole video.

> Example: a student walks into the Gateway entrance and becomes a medieval knight entering a fantasy kingdom, then turns back into a student on the way out.

---

## Background

Existing tools already handle each piece of the problem:

| Task | Existing tools |
| --- | --- |
| Restyling real scenes | Diffusion and flow-matching models (Stable Diffusion + ControlNet, FLUX) with depth and edge conditioning |
| Segmenting and tracking people | SAM 2 |
| Turning people into stylized characters | Image- and video-to-video generation with pose and reference conditioning |
| Compositing | Masking and blending |

When these tools are chained together, the results still have problems:

- **Temporal flicker** between frames
- **Shape and identity drift**: object geometry changes, and characters' faces, clothing and proportions change
- **Visible seams** at the zone boundary, especially when people cross it
- **Heavy GPU compute**, so real-time use is out of reach

## Approach

1. **Capture.** Film people walking naturally through a recognizable campus spot (e.g. Sather Gate or the Gateway building) with a **fixed camera**.
2. **Define the zone.** In the first version, the zone is drawn by hand and stays in one place.
3. **Stylize.** Restyle everything inside the zone, including anyone who enters, using pretrained diffusion and flow-matching models with depth and edge conditioning.
   - *Still deciding:* whether to segment people with SAM 2 and stylize them separately from the background.
4. **Blend.** Composite the stylized region back into the original frame:
   - Baseline: Gaussian/Laplacian pyramid blending from class
   - Next: soft masking and boundary-aware compositing
5. **Keep frames consistent.** Reuse the same prompts and similar image-to-image conditioning across nearby frames to keep the output stable over time.

### What's new

The project pairs **pretrained style transfer** with **better boundary blending**, while keeping **consecutive frames consistent**. We expect this to work for two reasons:

- Strong pretrained models handle the styling.
- A fixed camera keeps the background, the zone location and alignment simple.

## Data

- **Video:** short fixed-camera clips filmed at recognizable campus locations (such as the Gateway), showing people walking into and out of the zone.
  - Lighting changes, motion blur and overlapping people can hurt consistency, so we start with simple scenes.
- **Style references:** for each target world, a small, consistent set of reference images from game environments or other art styles. Quality and style vary widely across sources, which is why each set is kept small and consistent.

## Evaluation

| Property | Metric |
| --- | --- |
| Style match | CLIP score |
| Geometry preservation | SSIM, keypoint alignment |
| Temporal stability (flicker) | Temporal warping error |
| Character identity | Visual check: identity, pose and clothing are preserved |
| Boundary quality | Visual check: the two worlds meet naturally at the zone edge |

**Success criterion:** a short video of a person walking through the portal, with both the person and the scene changing smoothly into the game style.

**Catching problems early:** stills are validated before video, and each pipeline stage is tested on its own.

## Timeline

The core video is targeted for early December, followed by the paper and website. See [ROADMAP.md](ROADMAP.md) for the detailed step-by-step plan.

| Date | Milestone |
| --- | --- |
| 11/13 | Initial proposal |
| by 11/24 | Check-in 1: stylized stills (SD vs. FLUX), portal composite, metrics |
| 11/30–12/4 | Check-in 2: first portal video, character stylization, flicker results |
| 12/8, 12/10 | 2-minute final presentation |
| 12/15 | 4-page workshop-style paper + project website |

## Deliverables

- A short **video** of a person walking through the portal, with both the person and the scene changing into the target world's style
- A **4-page workshop-style paper** describing the method, related work, metrics and ablations
- A **project website** with the video, side-by-side comparisons and figures

## Repository Layout

```
data/
  raw/          # original video clips (not in git; share via Drive)
  frames/       # extracted frames (not in git)
  masks/        # hand-drawn zone masks
  style_refs/   # reference images for each target world
src/            # pipeline code: stylization, blending, consistency
eval/           # metrics: CLIP score, SSIM, keypoints, warping error
notebooks/      # experiments and figures
outputs/        # generated stills and videos (not in git)
```

Set up the environment with:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Known Challenges

- Flicker and identity drift across frames
- Seams at the zone boundary as people walk across it
- Lighting changes, motion blur and occlusion in real footage
- GPU cost of per-frame diffusion (real time is not a goal)
