"""Court detection evaluation.

1) Synthetic: random camera poses rendered with tests' synthetic court; reports corner error.
2) Real clips: for each video, detect the court on 4-second median frames and on single frames,
   writes contact sheets for manual review, and (if eval/court_review.csv exists) reports accuracy
   against the reviewed labels.

    python eval/eval_court.py --videos data/videos --out outputs/eval_court
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

from surai.court import detect  # noqa: E402
from surai.render import draw_court  # noqa: E402


def synthetic(n: int = 40, seed: int = 1) -> dict:
    from test_court import camera, corner_error, synthetic_court

    rng = np.random.default_rng(seed)
    errs, fails = [], 0
    for k in range(n):
        H = camera(far_y=rng.uniform(100, 260), near_y=rng.uniform(560, 700), far_half=rng.uniform(150, 300),
                   near_half=rng.uniform(420, 640), cx=rng.uniform(560, 720))
        fit = detect.detect(synthetic_court(H, seed=k))
        if fit is None:
            fails += 1
            continue
        errs.append(corner_error(H, fit.H))
    errs = np.array(errs)
    return {"n": n, "found": n - fails, "within_5px": int((errs < 5).sum()), "median_corner_err_px":
            round(float(np.median(errs)), 2) if len(errs) else None,
            "max_corner_err_px": round(float(errs.max()), 2) if len(errs) else None}


def real(videos: Path, out: Path, per_video: int = 6) -> list[dict]:
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for v in sorted(videos.glob("*.mp4")):
        cap = cv2.VideoCapture(str(v))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        tiles = []
        for k, f0 in enumerate(np.linspace(0, n - int(4 * fps) - 2, per_video).astype(int)):
            frames = []
            for f in np.linspace(f0, f0 + int(4 * fps), 7).astype(int):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
                ok, im = cap.read()
                if ok:
                    frames.append(im)
            bg = np.median(np.stack(frames), axis=0).astype(np.uint8)
            t = time.time()
            fit = detect.detect(bg)
            dt = time.time() - t
            img = bg.copy()
            if fit is not None:
                draw_court(img, fit.H, color=(0, 0, 255), thickness=2)
            key = f"{v.stem}#{k}"
            cv2.putText(img, key, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            tiles.append(cv2.resize(img, (640, 360)))
            rows.append({"key": key, "frame": int(f0), "found": fit is not None,
                         "score": round(fit.score, 3) if fit else None, "seconds": round(dt, 1)})
        cap.release()
        sheet = np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles) - len(tiles) % 3, 3)])
        cv2.imwrite(str(out / f"{v.stem}.jpg"), sheet)
    return rows


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--videos", default=ROOT / "data" / "videos")
    p.add_argument("--out", default=ROOT / "outputs" / "eval_court")
    p.add_argument("--review", default=ROOT / "eval" / "court_review.csv")
    args = p.parse_args()
    report = {"synthetic": synthetic()}
    print("synthetic:", report["synthetic"])
    rows = real(Path(args.videos), Path(args.out))
    report["real"] = rows
    review = Path(args.review)
    if review.exists():
        with open(review, newline="") as f:
            labels = {r["key"]: r["label"] for r in csv.DictReader(f)}
        # correct: a court is visible and the fit was checked; reject: no single court in the window,
        # so the right answer is "not found"; uncertain: could not be judged by eye.
        scored = [r for r in rows if labels.get(r["key"]) in ("correct", "reject")]
        correct = sum(1 for r in scored if r["found"] == (labels[r["key"]] == "correct"))
        report["real_accuracy"] = {"judged": len(scored), "correct": correct,
                                   "uncertain": sum(1 for v in labels.values() if v == "uncertain"),
                                   "accuracy": round(correct / max(1, len(scored)), 3)}
        print("real:", report["real_accuracy"])
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "report.json").write_text(json.dumps(report, indent=1))
    print("contact sheets and report.json in", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
