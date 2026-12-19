"""Experiment: classify ball-track turns into hit / bounce / nothing with a small learned model.

Candidates are permissive turns of the ball track (as in event_sheets.turns). Features describe the
ball motion around the turn and where it is relative to the nearest player box and the court.
The model is trained on the tuning label set and scored on the final set with the same matching as
eval_events_v2 (+-3 frames, reviewed segments, ignore list). The pipeline's own events are scored
on the same candidates for comparison.

    python eval/event_classifier_exp.py --runs ~/surai-data/eval/ev2/runs/v0.4base
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "eval"))

from event_sheets import turns  # noqa: E402
from surai.court import model  # noqa: E402
from surai.court.model import project  # noqa: E402

TOL = 3
REVIEW = ROOT / "eval" / "event_review" / "v2"


def load(run: Path, analysis: str):
    r = json.load(open(run / analysis / "analysis.json"))
    n = r["video"]["frames"]
    xy = np.full((n + 30, 2), np.nan)
    for f, x, y, _ in r["ball"]["rows"]:
        xy[f] = (x, y)
    players = {s: {row[0]: row for row in v["rows"]} for s, v in r["players"].items()}
    H = [None] * (n + 30)
    for seg in r["court"]:
        if seg["found"]:
            h = np.array(seg["homography_court_to_image"])
            for f in range(seg["start_frame"], seg["end_frame"]):
                H[f] = h
    return r, xy, players, H


def features(t: int, xy: np.ndarray, players: dict, H: list, fps: float, height: int) -> list[float]:
    k = max(2, int(round(0.1 * fps)))
    p0, p1, p2 = xy[t - k], xy[t], xy[t + k]
    v1, v2 = (p1 - p0) / height, (p2 - p1) / height
    s1, s2 = np.linalg.norm(v1), np.linalg.norm(v2)
    ang = np.degrees(np.arccos(np.clip(np.dot(v1, v2) / max(1e-9, s1 * s2), -1, 1)))
    best = None
    for slot, rows in players.items():
        b = rows.get(t)
        if b is None:
            continue
        x1, y1, x2, y2 = b[1:5]
        h = y2 - y1
        rx = (p1[0] - (x1 + x2) / 2) / h
        ry = (p1[1] - y1) / h
        d = np.hypot(max(0, abs(rx) - 0.3), max(0, -ry, ry - 1))
        if best is None or d < best[0]:
            best = (d, rx, ry, 1.0 if slot.startswith("near") else 0.0, h / height)
    if best is None:
        best = (5.0, 0.0, 0.0, 0.5, 0.0)
    cy, cx_in = 0.5, 0.0
    if H[t] is not None:
        c = project(np.linalg.inv(H[t]), p1[None])[0]
        cy = c[1] / model.LENGTH
        cx_in = float(-1 <= c[0] <= model.WIDTH + 1)
    return [v1[0], v1[1], v2[0], v2[1], s1, s2, ang, *best, cy, cx_in, p1[1] / height]


def candidates(xy: np.ndarray) -> list[int]:
    return turns(xy, k=2, min_angle=20.0, min_move=1.0)


def dataset(split: str, run: Path):
    X, y, meta = [], [], []
    for p in sorted((REVIEW / split).glob("*.json")):
        lab = json.load(open(p))
        r, xy, players, H = load(run, lab["analysis"])
        fps, height = r["video"]["fps"], r["video"]["height"]
        kinds = lab.get("kinds", ["hit", "bounce"])
        hits = [int(f) for f in lab["hit"]]
        bounces = [int(f) for f in lab["bounce"]]
        ign = lab.get("ignore", [])
        for t in candidates(xy):
            if t < 4 or t + 4 >= len(xy) or not any(a <= t < b for a, b in lab["segments"]):
                continue
            if any(np.isnan(xy[t + d][0]) for d in (-3, 0, 3)):
                continue
            near = lambda L: any(abs(t - g) <= TOL for g in L)  # noqa: E731
            if near(hits) and "hit" in kinds:
                cls = 1
            elif near(bounces):
                cls = 2
            elif near(ign) or "hit" not in kinds and False:
                continue
            else:
                cls = 0
            X.append(features(t, xy, players, H, fps, height))
            y.append(cls)
            meta.append((p.stem, t, kinds))
    return np.array(X), np.array(y), meta


def score(split: str, run: Path, predict) -> dict:
    """Match predicted events against labels like eval_events_v2."""
    tot = {"hit": [0, 0, 0], "bounce": [0, 0, 0]}
    for p in sorted((REVIEW / split).glob("*.json")):
        lab = json.load(open(p))
        r, xy, players, H = load(run, lab["analysis"])
        evs = predict(lab, r, xy, players, H)
        segs, ign = lab["segments"], lab.get("ignore", [])
        for kind in ("hit", "bounce"):
            if kind not in lab.get("kinds", ["hit", "bounce"]):
                continue
            gt = sorted(int(f) for f in (lab["hit"] if kind == "hit" else lab["bounce"]))
            pred = [f for k_, f in evs if k_ == kind and any(a <= f < b for a, b in segs)]
            used, tp, fp = set(), 0, 0
            for f in pred:
                m = [g for g in gt if abs(g - f) <= TOL and g not in used]
                if m:
                    used.add(min(m, key=lambda g: abs(g - f)))
                    tp += 1
                elif not any(abs(f - g) <= TOL for g in ign):
                    fp += 1
            tot[kind][0] += tp
            tot[kind][1] += fp
            tot[kind][2] += len(gt) - tp
    out = {}
    for kind, (tp, fp, fn) in tot.items():
        pr, rc = tp / max(1, tp + fp), tp / max(1, tp + fn)
        out[kind] = (tp, fp, fn, round(2 * pr * rc / max(1e-9, pr + rc), 3))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    args = ap.parse_args()
    run = Path(args.runs).expanduser()
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    Xt, yt, _ = dataset("tune", run)
    print("tune candidates", len(yt), "hits", int((yt == 1).sum()), "bounces", int((yt == 2).sum()))

    def pipeline_events(lab, r, xy, players, H):
        return [(e["type"], e["frame"]) for e in r["events"]]

    print("pipeline  final", score("final", run, pipeline_events))
    models = {
        "logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0)),
        "gboost": GradientBoostingClassifier(n_estimators=150, max_depth=2, random_state=0),
    }
    for name, clf in models.items():
        clf.fit(Xt, yt)

        def learned(lab, r, xy, players, H, clf=clf):
            fps, height = r["video"]["fps"], r["video"]["height"]
            out = []
            for t in candidates(xy):
                if t < 4 or t + 4 >= len(xy) or any(np.isnan(xy[t + d][0]) for d in (-3, 0, 3)):
                    continue
                c = int(clf.predict([features(t, xy, players, H, fps, height)])[0])
                if c:
                    out.append(("hit" if c == 1 else "bounce", t))
            return out

        def hybrid(lab, r, xy, players, H, clf=clf):
            """Pipeline hits kept; the model only re-labels pipeline hits it calls bounces, and adds bounces."""
            fps, height = r["video"]["fps"], r["video"]["height"]
            out = []
            for e in r["events"]:
                t = e["frame"]
                if e["type"] == "hit" and 4 <= t < len(xy) - 4 and not any(np.isnan(xy[t + d][0]) for d in (-3, 0, 3)):
                    if int(clf.predict([features(t, xy, players, H, fps, height)])[0]) == 2:
                        out.append(("bounce", t))
                        continue
                out.append((e["type"], t))
            return out

        print(name, "learned final", score("final", run, learned), "| hybrid final", score("final", run, hybrid))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
