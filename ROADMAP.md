# Project Roadmap

A step-by-step plan for building the alternate-reality zone video. See [README.md](README.md) for the project overview.

## Course Milestones

| Date | Milestone | What we bring |
| --- | --- | --- |
| 11/13 | Initial proposal | ✅ Done |
| **by 11/24** | **Check-in 1** (5–10 min with a GSI, ≥2 members) | Proposal v2 + stylized stills, composite, metrics |
| **11/30–12/4** | **Check-in 2** (5–10 min with a GSI, ≥2 members) | Proposal v3 + first portal video, flicker results |
| 12/8 or 12/10 | Final presentation (2 min, in lecture) | Hero video + one-slide story |
| **12/15** | Final report | 4-page workshop-style paper (280A) + project website |

## Team Roles

Fill in names. Everyone contributes to writing and check-ins, but each area has one owner.

| Role | Owner | Responsibilities |
| --- | --- | --- |
| Data + compositing | | Filming, frame extraction, zone mask, pyramid / soft blending, boundary handling |
| Stylization | | SD + ControlNet vs. FLUX, prompts, style references, character stylization |
| Video + consistency | | Per-frame pipeline, temporal consistency, optical flow, video encoding |
| Evaluation + communication | | Metrics, figures, proposal updates, paper, website, presentation |

---

## Phase 0: Setup (Nov 19–20)

- [ ] Book a **GSI office-hours slot for Check-in 1 by Nov 24** (do this first)
- [ ] Set up the repo layout: `data/`, `src/`, `notebooks/`, `outputs/`, `eval/`
- [ ] Create the Python environment (PyTorch, `diffusers`, `transformers`, OpenCV, `scikit-image`, `open_clip`)
- [ ] Get GPU access (lab machine, Colab Pro, or a cloud instance) and confirm SD + ControlNet and FLUX both load and fit in memory
- [ ] Pick the **filming location** (Gateway or Sather Gate) and the **target world** (e.g. medieval fantasy)
- [ ] Gather a **style reference set** of 5–10 images that share one consistent art style
- [ ] Write the **base prompt** and negative prompt for the target world

**Checkpoint:** one test image generated on the GPU with each model.

## Phase 1: Data Capture (Nov 20–22)

- [ ] Film 3–5 short clips (10–20 s) with a **tripod-mounted, fixed camera**
  - Start simple: even lighting, one person (a teammate), slow walking, no overlap
  - Record at least one clip with a person walking **into and then out of** the zone
  - Film a few extra takes; footage is cheap and re-filming later is not
- [ ] Extract frames at a fixed rate (e.g. 8–12 fps to start, to keep compute down)
- [ ] Hand-draw the **zone mask** once on a reference frame; it applies to every frame because the camera doesn't move
- [ ] Save a clean background plate (a frame with no people), which is useful for compositing and debugging
- [ ] Note the data's limits for the proposal: resolution, lighting, motion blur, how many crossings

**Checkpoint:** one clean clip, its frames, and a binary zone mask.

## Phase 2: Still Baseline and Composite (Nov 21–23)

The minimal first experiment from the proposal. It also provides the results for Check-in 1.

- [ ] Choose one representative frame containing a person
- [ ] Compute conditioning maps: **depth** (e.g. Depth Anything / MiDaS) and **edges** (Canny)
- [ ] Stylize the frame with **Stable Diffusion + ControlNet** (depth and/or Canny), image-to-image
- [ ] Stylize the same frame with **FLUX** (with its depth/edge conditioning variant if available)
- [ ] Sweep a few key settings: denoising strength, ControlNet weight, guidance scale, seed
- [ ] Implement the metrics used from here on:
  - **CLIP score** against the text prompt and the reference images (style match)
  - **SSIM** against the original, on grayscale or edge maps (geometry)
  - **Keypoint alignment**: match features (SIFT/ORB) between original and stylized, then report inlier ratio / reprojection error
- [ ] Composite the stylized zone back into the frame three ways: **hard mask**, **Laplacian pyramid blending**, **feathered soft mask**
- [ ] Make figures: SD vs. FLUX grid, metric table, three-way composite comparison

**Decision rule:** prefer the model with the best geometry preservation among those that clearly read as the target style. Record the choice in the decision log.

## ✅ Check-in 1 (by Nov 24)

- [ ] Write **Proposal v2**: about 1 page of narrative text + about 2 pages of figures
  - Tell it as a story, not a list of answers to the course's proposal questions
  - Add the new section **"What have you tried so far, and what do the results say?"** using the Phase 2 results, including what didn't work
  - Update next steps to name the minimal next experiment (character stylization on a few frames)
- [ ] Bring: the SD vs. FLUX comparison, metrics, the best still composite, one sample frame from the footage
- [ ] Prepare 2–3 specific questions for the GSI (e.g. "Is the single-pass approach enough, or should we segment people?")
- [ ] At least 2 members attend; write down the feedback in the decision log

## Phase 3: Character Stylization (Nov 25–28)

*Note: Thanksgiving is Nov 26, so plan around reduced availability.*

- [ ] **Option A (simpler, default):** stylize the whole zone, person included, in one pass
- [ ] **Option B:** segment the person with **SAM 2**, stylize the person separately (pose-conditioned, e.g. OpenPose ControlNet), then layer them over the stylized background
- [ ] Run both on 2–3 frames and judge identity, pose and clothing preservation
- [ ] Pick A or B and record the choice in the decision log

**Checkpoint:** a stylized person who is clearly the same person (pose, build, clothing silhouette) in the new style.
**Fallback:** if Option B isn't clearly better by Nov 28, keep Option A. Simple is the goal.

## Phase 4: Video and Temporal Consistency (Nov 27–Dec 2)

- [ ] Run the chosen pipeline over every frame of one clip
- [ ] Hold everything fixed across frames: **same prompt, same seed, same settings, same references**
- [ ] Add consistency tricks one at a time and measure each:
  - Stylize the **static background once** from the clean plate and reuse it, so only the people get re-generated each frame
  - Initialize each frame from the previous stylized frame (image-to-image chaining)
  - Optical-flow warping (e.g. RAFT) of the previous output as a guide
- [ ] Implement **temporal warping error**: warp frame *t−1* to *t* with optical flow and measure the difference in the stylized output
- [ ] Encode frames back into a video; make side-by-side (original | ours) versions

**Checkpoint:** a first video of a person crossing into the zone, with flicker measured.
**Fallback:** if per-frame generation flickers too much, keep the stylized background plate and stylize only the people, or lower the frame rate.

## ✅ Check-in 2 (Nov 30–Dec 4, aim for Dec 2–3)

- [ ] Write **Proposal v3**: update the narrative with the video results and what changed since Check-in 1
- [ ] Bring: the first portal video, a flicker comparison (with vs. without each consistency trick), a character still comparison
- [ ] Show the remaining problems honestly (e.g. seams when crossing) and the plan to fix them
- [ ] Ask the GSI which result is most compelling to highlight in the final presentation and paper

## Phase 5: Boundary Refinement and Hero Video (Dec 3–7)

This finishes the core video, roughly matching the proposal's "before the first weekend in December" target.

- [ ] Handle people **crossing** the boundary: the part of the body inside the zone is stylized, the part outside is not
- [ ] Use the person mask (SAM 2 or frame differencing against the clean plate) to refine the blend near the person
- [ ] Try **boundary-aware compositing**: blend width that adapts near edges, or a small transition band
- [ ] Watch the crossing frames in slow motion and fix visible pops
- [ ] Render the **hero video**: one person walking in and out of the portal, as polished as possible

**Checkpoint:** a person walking in and out with no visible seam or sudden jump.

## Phase 6: Final Presentation (Dec 7–10)

- [ ] Build a **2-minute** presentation: the hero video first, then one slide on how it works and one on results
- [ ] Rehearse to time; a 2-minute slot leaves room for one idea only
- [ ] Present on 12/8 or 12/10 in lecture (attendance expected)

## Phase 7: Paper and Website (Dec 5–15)

- [ ] Run all metrics on the final video: CLIP score, SSIM, keypoint alignment, warping error
- [ ] Ablations against simpler versions: hard mask vs. pyramid vs. soft blending; with vs. without each consistency trick; whole-frame vs. zone stylization
- [ ] Write the **4-page workshop-style paper**:
  - Introduction (the idea in plain language + hero figure)
  - Related work: Stable Diffusion / ControlNet, FLUX, SAM 2, video stylization and temporal consistency, Laplacian pyramid blending. Be clear about what we built on and what we added
  - Method (pipeline diagram)
  - Experiments (metrics table, ablations, qualitative figures)
  - Limitations and failure cases
- [ ] Build the **project website**: embedded hero video, side-by-side comparisons, pipeline figure, link to the paper
- [ ] Update the README with results and links
- [ ] Final check: every member can explain each part of the pipeline; claims in the paper match what the results show

**Due: Dec 15.**

---

## Stretch Goals (only if the hero video is done)

- Multiple target worlds from the same footage
- More complex scenes: several people, overlap, lighting changes
- A moving or animated zone boundary
- Faster inference (fewer steps, distilled models)

## Risks

| Risk | Mitigation |
| --- | --- |
| No results ready for Check-in 1 | Phase 2 stills are enough; a negative result with analysis is acceptable |
| GPU time or memory runs out | Lower resolution and frame rate; stylize the background once and reuse it |
| Flicker can't be fixed | Static stylized background plus per-frame person layer only |
| Character identity drifts | Lower denoising strength; pose + reference conditioning; fall back to Option A |
| Seams at the boundary | Wider soft mask; pyramid blending; person-aware masks |
| Footage problems (blur, lighting) | Re-film on a calm, evenly lit day; slower walking |
| Scope creep | Default to the simpler option; protect the hero video first |

## Decision Log

Record key choices and GSI feedback here as you make them.

| Date | Decision / feedback | Reason |
| --- | --- | --- |
| | Filming location: | |
| | Target world: | |
| | Model (SD vs. FLUX): | |
| | Check-in 1 feedback: | |
| | Character approach (A vs. B): | |
| | Blending method: | |
| | Check-in 2 feedback: | |
