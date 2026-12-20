"""Learned hit / bounce classifier for ball-track turns.

Training labels: eval/event_review/v2/train/*.json (from eval/label_events.py). Each candidate turn
is labelled hit, bounce, none or unclear (unclear is skipped). Features per candidate:

- ball motion around the turn (velocities, speeds, angle, vertical reversal), image-normalised
- nearest player: offset of the ball from the box (box heights), near/far side, box size
- court: projected position (y along the court, inside or not)
- image cues for height (optional): mean darkness just below the ball (a bouncing ball sits on its
  shadow), local contrast around the ball, ball blob size relative to the median track size
- audio onset strength near the frame (racket and bounce sounds), normalised per video

Model selection uses leave-one-video-out cross validation on the training labels; the metric is the
event F1 of the resulting hit / bounce calls on those files (same +-3 frame matching as the final
evaluation). The chosen model is saved to ~/surai-data/weights/event_clf.pkl.

    python train/event_classifier.py --select           # cross validation report
    python train/event_classifier.py --fit --model gb   # fit on all training labels and save
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "eval"))


from surai.event_model import Clip, features_for  # noqa: E402

TRAIN = ROOT / "eval" / "event_review" / "v2" / "train"
WEIGHTS = Path.home() / "surai-data" / "weights" / "event_clf.pkl"
CACHE = Path.home() / "surai-data" / "eval" / "clf_cache"
TOL = 3


# ----------------------------------------------------------------------------- loading


def cached_features(c: Clip, ts: list[int], groups: tuple[str, ...]) -> np.ndarray:
    CACHE.mkdir(parents=True, exist_ok=True)
    key = CACHE / f"{c.analysis.parent.name}_{'-'.join(groups)}_{hash(tuple(ts)) & 0xffffffff:x}.npy"
    if key.exists():
        return np.load(key)
    X = features_for(c, ts, groups)
    np.save(key, X)
    return X


# ----------------------------------------------------------------------------- data

def load_train() -> list[dict]:
    items = []
    for p in sorted(TRAIN.glob("*.json")):
        lab = json.load(open(p))
        items.append({"name": p.stem, "lab": lab, "video_key": Path(lab["video_path"]).stem})
    return items


def labelled(item: dict, groups: tuple[str, ...]):
    lab = item["lab"]
    c = Clip(lab["analysis_path"], lab["video_path"])
    pts = [(t, 1) for t in lab["hit"]] + [(int(t), 2) for t in lab["bounce"]] + [(t, 0) for t in lab.get("none", [])]
    pts = [(t, y) for t, y in pts if 6 <= t < c.n - 6 and not any(np.isnan(c.xy[t + d][0]) for d in (-2, 0, 2))
           and c.H[t] is not None]
    ts = [t for t, _ in pts]
    return c, ts, np.array([y for _, y in pts]), cached_features(c, ts, groups)


def make_model(name: str):
    from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if name == "lr":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.5, class_weight="balanced"))
    if name == "rf":
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced", random_state=0)
    return GradientBoostingClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, random_state=0)


def select(args) -> None:
    items = load_train()
    videos = sorted({it["video_key"] for it in items})
    print("training files", len(items), "videos", videos)
    group_sets = {
        "motion": ("motion",), "+player": ("motion", "player"), "+court": ("motion", "player", "court"),
        "+image": ("motion", "player", "court", "image"), "+audio": ("motion", "player", "court", "image", "audio"),
    }
    data = {}
    for gname, groups in group_sets.items():
        data[gname] = [(it["video_key"], *labelled(it, groups)[1:]) for it in items]
    n = sum(len(d[2]) for d in data["motion"])
    ys = np.concatenate([d[2] for d in data["motion"]])
    print("labelled candidates", n, "hits", int((ys == 1).sum()), "bounces", int((ys == 2).sum()),
          "none", int((ys == 0).sum()))
    for gname in group_sets:
        for mname in ("lr", "rf", "gb"):
            tot = np.zeros((3, 3), int)
            for v in videos:
                tr = [d for d in data[gname] if d[0] != v]
                te = [d for d in data[gname] if d[0] == v]
                if not te:
                    continue
                X = np.vstack([d[3] for d in tr])
                y = np.concatenate([d[2] for d in tr])
                m = make_model(mname).fit(X, y)
                for d in te:
                    p = m.predict(d[3])
                    for a, b in zip(d[2], p):
                        tot[a, b] += 1
            f = {}
            for k, name in ((1, "hit"), (2, "bounce")):
                tp = tot[k, k]
                pr = tp / max(1, tot[:, k].sum())
                rc = tp / max(1, tot[k, :].sum())
                f[name] = round(2 * pr * rc / max(1e-9, pr + rc), 3)
            print(f"{gname:8s} {mname}  hit F1 {f['hit']}  bounce F1 {f['bounce']}  "
                  f"(bounce->hit {tot[2, 1]}, hit->bounce {tot[1, 2]})")


def fit(args) -> None:
    groups = tuple(args.groups.split(","))
    items = load_train()
    X, y = [], []
    for it in items:
        _, _, yy, XX = labelled(it, groups)
        X.append(XX)
        y.append(yy)
    m = make_model(args.model).fit(np.vstack(X), np.concatenate(y))
    WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    pickle.dump({"model": m, "groups": groups, "name": args.model}, open(WEIGHTS, "wb"))
    print("saved", WEIGHTS, "trained on", sum(len(v) for v in y), "candidates")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--select", action="store_true")
    ap.add_argument("--fit", action="store_true")
    ap.add_argument("--model", default="gb")
    ap.add_argument("--groups", default="motion,player,court")
    args = ap.parse_args()
    if args.select:
        select(args)
    if args.fit:
        fit(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
