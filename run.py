"""Highlight motion in a video file.

Usage:
    python run.py input.mp4 output.mp4
    python run.py --demo output.mp4        (uses a generated low-light scene)
    python run.py 0 output.mp4             (webcam; press q to stop)
"""
from __future__ import annotations

import argparse

import cv2

from nightvision import EDGE_DETECTORS, MotionHighlighter, Params
from nightvision.synthetic import make_scene


def frames_from(source: str):
    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not cap.isOpened():
        raise SystemExit(f"cannot open video source: {source}")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield frame
    finally:
        cap.release()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", nargs="?", help="video file or webcam index")
    ap.add_argument("output", help="output video file (.mp4)")
    ap.add_argument("--demo", action="store_true", help="use a generated low-light scene")
    ap.add_argument("--detector", default="canny+laplacian", choices=EDGE_DETECTORS)
    ap.add_argument("--diff-thresh", type=int, default=15)
    ap.add_argument("--frame-gap", type=int, default=2)
    ap.add_argument("--clip-limit", type=float, default=2.0)
    ap.add_argument("--show", action="store_true", help="show a preview window")
    args = ap.parse_args()

    if args.demo:
        frames = make_scene("human", n_frames=90, seed=7)[0]
    elif args.input:
        frames = frames_from(args.input)
    else:
        ap.error("give an input video or use --demo")

    hl = MotionHighlighter(Params(detector=args.detector, diff_thresh=args.diff_thresh,
                                  frame_gap=args.frame_gap, clip_limit=args.clip_limit))
    writer, count = None, 0
    for frame in frames:
        out, _, _ = hl.process(frame)
        if writer is None:
            h, w = out.shape[:2]
            writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), 20, (w, h))
        writer.write(out)
        count += 1
        if args.show:
            cv2.imshow("motion", out)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    print(f"wrote {count} frames to {args.output}")


if __name__ == "__main__":
    main()
