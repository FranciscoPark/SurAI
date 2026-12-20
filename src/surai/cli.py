"""Command line: ``surai analyze VIDEO -o OUT`` and ``surai court IMAGE``."""

from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="surai", description="Tennis doubles video analysis")
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("analyze", help="analyse a match video")
    a.add_argument("video")
    a.add_argument("-o", "--out", default="surai_out", help="output directory")
    a.add_argument("--start", type=float, default=0.0, help="start time in seconds")
    a.add_argument("--duration", type=float, default=None, help="seconds to analyse (default: to the end)")
    a.add_argument("--player-model", choices=["nano", "small", "medium"], default="medium")
    a.add_argument("--player-stride", type=int, default=2, help="run the player detector every N frames")
    a.add_argument("--max-fps", type=float, default=30.0,
                   help="analyse at most this many frames per second (60 fps videos use every 2nd frame); 0 = all")
    a.add_argument("--device", default="auto", help="auto, cpu, cuda or mps")
    a.add_argument("--ball-weights", default=None, help="local WASB weights file (default: download)")
    a.add_argument("--no-video", action="store_true", help="write only analysis.json")
    a.add_argument("--event-model", default=None,
                   help="learned hit/bounce classifier (pickle from train/event_classifier.py); off by default")
    a.add_argument("--reuse-detections", action="store_true",
                   help="reuse OUT/detections.pkl from an earlier run (re-run only tracking, events and rendering)")

    c = sub.add_parser("court", help="detect the court in one image and save a drawing")
    c.add_argument("image")
    c.add_argument("-o", "--out", default="court.jpg")

    args = p.parse_args(argv)
    if args.cmd == "analyze":
        from .pipeline import analyze

        r = analyze(args.video, args.out, start=args.start, duration=args.duration,
                    player_model=args.player_model, player_stride=args.player_stride,
                    max_fps=args.max_fps or None, device=args.device,
                    ball_weights=args.ball_weights, render=not args.no_video,
                    reuse=args.reuse_detections, event_model=args.event_model)
        s = r["stats"]
        print(f"rallies {s['rallies']}, rally shots {s['rally_shots']}, rally bounces {s['rally_bounces']}, "
              f"ball visible {s['ball_visible_ratio']:.0%}, court found {s['court_found_ratio']:.0%}")
        return 0
    if args.cmd == "court":
        import cv2

        from .court import detect
        from .render import draw_court

        img = cv2.imread(args.image)
        if img is None:
            print(f"cannot read {args.image}", file=sys.stderr)
            return 2
        fit = detect.detect(img)
        if fit is None:
            print("no court found")
            return 1
        draw_court(img, fit.H)
        cv2.imwrite(args.out, img)
        print(f"score {fit.score:.3f}, visible {fit.visible:.3f} -> {args.out}")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
