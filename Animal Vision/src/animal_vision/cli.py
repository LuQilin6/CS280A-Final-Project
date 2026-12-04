"""Command line: animal-vision run | transition ..."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from .core.cameras import camera_from_config, hfov_for_frame
from .core.colorspace import to_u8
from .core.context import CameraProfile, ProcessingContext
from .core.profiles import AnimalProfile, MissingParameter
from .io.decode import SourceInfo, estimate_auto_exposure_ev, is_image, iter_linear_frames, probe
from .io.video import VideoSink, frame_to_output, save_image
from .presets import build_pipeline
from .spectral.uv import METHODS as UV_METHODS
from .temporal.response import playback_speed
from .transitions.descent import render_descent_video
from .transitions.timeline import FEATURES, KeyframeTimeline, TransitionConfig
from .transitions.video import render_transition_video


def _side_by_side(original_u8: np.ndarray, animal_u8: np.ndarray) -> np.ndarray:
    h = animal_u8.shape[0]
    scale = h / original_u8.shape[0]
    left = cv2.resize(original_u8, (max(int(original_u8.shape[1] * scale), 1), h), interpolation=cv2.INTER_AREA)
    return np.concatenate([left, animal_u8], axis=1)


def _load_source(args: argparse.Namespace) -> tuple[SourceInfo, CameraProfile, list[str]]:
    """Probe the input, build the camera model, decide exposure. Returns (info, camera, notes)."""
    notes: list[str] = []
    info = probe(args.input, args.max_long_side)
    if args.hfov is not None:
        camera = CameraProfile(hfov_deg=args.hfov, width=info.width, height=info.height)
        fov_note = f"input camera horizontal FOV {args.hfov:.0f} deg (from --hfov)"
    elif args.camera:
        camera, fov_note = camera_from_config(args.camera, info.width, info.height)
    else:
        hfov = hfov_for_frame(args.fov_long, info.width, info.height)
        camera = CameraProfile(hfov_deg=hfov, width=info.width, height=info.height)
        fov_note = (f"input camera FOV along the long side {args.fov_long:.0f} deg -> horizontal FOV {hfov:.0f} deg "
                    f"for a {info.width}x{info.height} frame")
    notes.append(fov_note + " is an ASSUMPTION (set --camera / --fov-long / --hfov); only this region is observed")
    if not info.is_image:
        if args.exposure == "auto":
            if info.transfer == "hlg":
                info.exposure_ev = estimate_auto_exposure_ev(args.input, info)
                notes.append(f"auto exposure {info.exposure_ev:+.2f} EV (95th-percentile luminance -> 0.8; one gain per clip)")
        else:
            info.exposure_ev = float(args.exposure)
            notes.append(f"manual exposure {info.exposure_ev:+.2f} EV")
        if info.transfer == "hlg":
            notes.append("HLG HDR input converted to SDR (approximate tone mapping)")
        if info.rotation:
            notes.append(f"video rotation {info.rotation} applied; working frame {info.width}x{info.height}")
    return info, camera, notes


def run(args: argparse.Namespace) -> int:
    profile = AnimalProfile.load_builtin(args.animal)
    reference = AnimalProfile.load_builtin("human")
    info, camera, source_notes = _load_source(args)
    options = {
        "uv_method": args.uv,
        "show_binocular": args.show_binocular,
        "save_stages": bool(args.save_stages),
        "compound_mode": args.compound_mode,
        "hex_borders": not args.no_hex_borders,
    }
    if args.canvas_width:
        options["canvas_width_px"] = args.canvas_width
    if args.process_ppd:
        options["process_ppd"] = args.process_ppd
    ctx = ProcessingContext(profile=profile, camera=camera, reference=reference, options=options)
    for n in source_notes:
        ctx.note(n)

    pipeline = build_pipeline()
    disabled = [s for s in (args.disable or "").split(",") if s]
    pipeline.validate(ctx, disabled)

    out_path = Path(args.out)
    sink: VideoSink | None = None
    fps = info.fps
    if not info.is_image and args.playback:
        speed = playback_speed(profile, reference)
        if speed is None:
            ctx.note("playback skipped: flicker fusion frequency unknown")
        else:
            fps = info.fps * speed
            ctx.note(f"playback speed {speed:.2f}x (ILLUSTRATIVE: human FFF / animal FFF), output {fps / max(args.stride, 1):.1f} fps")
            if fps / max(args.stride, 1) < 20:
                ctx.note("output frame rate is low (choppy); frame interpolation would help but is not applied")

    n = 0
    for src_lin in iter_linear_frames(args.input, info, args.max_frames, args.stride):
        frame = pipeline.run(src_lin, ctx, disabled)
        out = frame_to_output(frame, camera.center_ppd, args.view)
        if args.compare:
            out = _side_by_side(to_u8(src_lin), out)
        if n == 0 and args.save_stages:
            for label, img in sorted(frame.stages.items()):
                save_image(Path(args.save_stages) / f"{label}.png", img)
        if is_image(out_path):
            save_image(out_path, out)          # an image output from a video keeps only the first frame
            n += 1
            break
        if sink is None:
            sink = VideoSink(out_path, fps / max(args.stride, 1))
        sink.write(out)
        n += 1
    if sink:
        sink.close()

    print(f"wrote {out_path} ({n} frame{'s' if n != 1 else ''}) species={profile.species} view={args.view}")
    print(f"assumed (non-biological or undocumented) parameters: {len(profile.assumed_fields())}")
    for note in ctx.notes:
        print(f"  note: {note}")
    return 0


def transition(args: argparse.Namespace) -> int:
    names = [s.strip() for s in args.animals.split(",") if s.strip()]
    profiles = {n: AnimalProfile.load_builtin(n) for n in dict.fromkeys(names)}
    reference = AnimalProfile.load_builtin("human")
    features = tuple(s for s in args.features.split(",") if s) if args.features else FEATURES
    cfg = TransitionConfig(names, segment_s=args.segment_s, hold_s=args.hold_s, mode=args.mode,
                           easing=args.easing, features=features)
    info, camera, source_notes = _load_source(args)

    def progress(i: int, n: int) -> None:
        if i % 60 == 0 or i == n:
            print(f"  {i}/{n} frames", flush=True)

    notes = render_transition_video(
        args.input, info, camera, cfg, profiles, reference, args.out,
        fps_out=args.fps, view=args.view, canvas_width_px=args.canvas_width or 1600,
        labels=not args.no_labels, max_seconds=args.max_seconds, progress=progress,
    )
    print(f"wrote {args.out}: {' -> '.join(names)}  mode={args.mode}  {cfg.duration_s:.1f} s")
    print("  note: intermediate states are ARTISTIC transition states, not real animal vision")
    for note in source_notes + notes:
        print(f"  note: {note}")
    return 0


def descent(args: argparse.Namespace) -> int:
    names = [s.strip() for s in args.animals.split(",") if s.strip()]
    profiles = {n: AnimalProfile.load_builtin(n) for n in dict.fromkeys(names)}
    reference = AnimalProfile.load_builtin("human")
    info, camera, source_notes = _load_source(args)
    duration = info.n_frames / info.fps if info.n_frames and info.fps else None
    if args.keyframes:
        times = [float(x) for x in args.keyframes.split(",")]
    elif duration:
        times = [duration * i / (len(names) - 1) for i in range(len(names))]
        source_notes.append(f"no --keyframes given: animals spread evenly over the {duration:.1f} s clip")
    else:
        raise ValueError("--keyframes is required for images")
    features = tuple(s for s in args.features.split(",") if s) if args.features else FEATURES
    timeline = KeyframeTimeline(names, times, mode=args.mode, easing=args.easing, features=features)

    def progress(i: int, n: int) -> None:
        if i % 60 == 0 or i == n:
            print(f"  {i}/{n} frames", flush=True)

    notes = render_descent_video(
        args.input, info, camera, timeline, profiles, reference, args.out,
        view=args.view, canvas_width_px=args.canvas_width or 1600, labels=not args.no_labels,
        compare=args.compare, stride=args.stride, start_s=args.start_s, end_s=args.end_s,
        retime=not args.no_retime, progress=progress,
    )
    print(f"wrote {args.out}: " + "  ->  ".join(f"{n}@{t:.1f}s" for n, t in zip(names, times)) + f"  mode={args.mode}")
    print("  note: keyframe times are an ESTIMATE of when the camera reaches each animal's height")
    print("  note: intermediate states are ARTISTIC transition states, not real animal vision")
    for note in source_notes + notes:
        print(f"  note: {note}")
    return 0


def _add_source_args(p: argparse.ArgumentParser, default_long_side: int) -> None:
    p.add_argument("input")
    p.add_argument("--hfov", type=float, default=None, help="horizontal FOV of the displayed frame in degrees (overrides --camera/--fov-long)")
    p.add_argument("--camera", default=None, help="camera config name in configs/cameras (e.g. iphone17pro_24mm)")
    p.add_argument("--fov-long", type=float, default=65.0, help="FOV along the longer image side in degrees (ASSUMED)")
    p.add_argument("--exposure", default="auto", help="'auto' (HLG clips only) or a gain in stops, e.g. -1.0")
    p.add_argument("--max-long-side", type=int, default=default_long_side, help="downscale video so its long side is at most this many pixels")
    p.add_argument("--canvas-width", type=int, default=None, help="width in pixels of the full-FOV display canvas")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="animal-vision", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="transform an image or video")
    _add_source_args(r, 1920)
    r.add_argument("--animal", default="dog", help="profile in configs/animals (human, dog, brown_rat, honey_bee)")
    r.add_argument("--out", required=True)
    r.add_argument("--view", choices=["full", "crop"], default="full")
    r.add_argument("--uv", choices=UV_METHODS, default="missing")
    r.add_argument("--process-ppd", type=float, default=None, help="override the processing resolution (pixels/degree)")
    r.add_argument("--compound-mode", choices=["hex", "smooth"], default="hex", help="compound-eye rendering")
    r.add_argument("--no-hex-borders", action="store_true")
    r.add_argument("--disable", default="", help="comma list: projection,receptors,acuity,compound_eye,display,overlay")
    r.add_argument("--save-stages", default=None, help="directory for intermediate stage images")
    r.add_argument("--show-binocular", action="store_true")
    r.add_argument("--compare", action="store_true", help="side-by-side with the original")
    r.add_argument("--playback", action="store_true", help="retime video by human FFF / animal FFF (illustrative)")
    r.add_argument("--max-frames", type=int, default=None)
    r.add_argument("--stride", type=int, default=1)

    t = sub.add_parser("transition", help="animate a change between animals (artistic intermediate states)")
    _add_source_args(t, 1280)
    t.add_argument("--animals", default="human,dog,brown_rat", help="comma list, first is the starting animal")
    t.add_argument("--out", required=True)
    t.add_argument("--mode", choices=["sequential", "simultaneous"], default="sequential")
    t.add_argument("--features", default="", help=f"sequential order, comma list from {','.join(FEATURES)}")
    t.add_argument("--segment-s", type=float, default=6.0)
    t.add_argument("--hold-s", type=float, default=1.5)
    t.add_argument("--easing", choices=["linear", "smoothstep", "cosine"], default="smoothstep")
    t.add_argument("--view", choices=["full", "crop"], default="full")
    t.add_argument("--fps", type=float, default=30.0)
    t.add_argument("--no-labels", action="store_true")
    t.add_argument("--max-seconds", type=float, default=None, help="render only the first N seconds (for previews)")

    d = sub.add_parser("descent", help="animal-vision transition synced to a clip where the camera is lowered")
    _add_source_args(d, 1280)
    d.add_argument("--animals", default="human,dog,brown_rat", help="comma list, first = starting height")
    d.add_argument("--keyframes", default="", help="clip times (s), one per animal: when the camera reaches that animal's height, e.g. 3,15,21")
    d.add_argument("--out", required=True)
    d.add_argument("--mode", choices=["sequential", "simultaneous"], default="sequential")
    d.add_argument("--features", default="", help=f"sequential order, comma list from {','.join(FEATURES)}")
    d.add_argument("--easing", choices=["linear", "smoothstep", "cosine"], default="smoothstep")
    d.add_argument("--view", choices=["full", "crop"], default="full")
    d.add_argument("--compare", action="store_true", help="original on the left")
    d.add_argument("--stride", type=int, default=2, help="use every Nth source frame (2 turns 60 fps into 30 fps)")
    d.add_argument("--start-s", type=float, default=0.0)
    d.add_argument("--end-s", type=float, default=None)
    d.add_argument("--no-retime", action="store_true", help="do not change playback speed for the temporal feature")
    d.add_argument("--no-labels", action="store_true")

    args = ap.parse_args(argv)
    try:
        if args.cmd == "run":
            return run(args)
        return transition(args) if args.cmd == "transition" else descent(args)
    except (MissingParameter, FileNotFoundError, ValueError, NotImplementedError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
