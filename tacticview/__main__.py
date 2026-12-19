"""Entry point.

    python -m tacticview                    # start the menu bar overlay app
    python -m tacticview image.png [--zone x1,y1,x2,y2,...] [--no-llm] [--save out.jpg]
    python -m tacticview match.mp4 --at 148.8 [--seconds 6] [--zone ...]   # explain the seconds before --at
"""
from __future__ import annotations

import argparse
import json
import sys


VIDEO_EXTS = (".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tacticview")
    ap.add_argument("image", nargs="?", help="analyse a still image or a video file instead of starting the app")
    ap.add_argument("--at", type=float, help="video only: the moment (seconds) to pause on")
    ap.add_argument("--seconds", type=float, default=6.0, help="video only: how much play before --at to watch")
    ap.add_argument("--zone", help="polygon as comma-separated pixel coords x1,y1,x2,y2,... (3+ points)")
    ap.add_argument("--question", help="optional question about the zone")
    ap.add_argument("--no-llm", action="store_true", help="skip the local model, print facts only")
    ap.add_argument("--save", help="write the annotated frame to this path")
    args = ap.parse_args(argv)

    if not args.image:
        from .app import run

        return run()

    import cv2
    import numpy as np

    from .explain import annotate
    from .pipeline import Capture

    clip = None
    if args.image.lower().endswith(VIDEO_EXTS):
        from .recorder import clip_from_file

        if args.at is None:
            print("--at is required for a video file", file=sys.stderr)
            return 1
        clip = clip_from_file(args.image, args.at, args.seconds)
        if clip is None:
            print(f"Could not read video around {args.at} s from {args.image}", file=sys.stderr)
            return 1
        frame = clip.frames[-1]
    else:
        frame = cv2.imread(args.image)
    if frame is None:
        print(f"Could not read {args.image}", file=sys.stderr)
        return 1
    zone = None
    if args.zone:
        vals = [float(v) for v in args.zone.split(",")]
        if len(vals) < 6 or len(vals) % 2:
            print("--zone needs at least 3 x,y pairs", file=sys.stderr)
            return 1
        zone = np.array(vals, float).reshape(-1, 2)

    cap = Capture(frame, (lambda: clip) if clip is not None else None)
    det = cap.detect()
    scene = cap.analyze(zone)
    out = {"scene": scene}
    if not args.no_llm:
        out["explanation"] = cap.explain_moment(zone, scene, args.question,
                                                progress=lambda t: print(t, file=sys.stderr))
    if clip is not None:
        out["clip"] = {"seconds": round(clip.duration, 1), "frames": len(clip.frames)}
    if args.save:
        cv2.imwrite(args.save, annotate(frame, det, zone))
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
