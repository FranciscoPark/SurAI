"""Hit / bounce evaluation on the expanded label sets in eval/event_review/v2/{tune,final}/.

Each label file names a pipeline output folder under ~/surai-data/outputs (``analysis``) whose
``detections.pkl`` is reused: the run copies it and recomputes tracking, events and rallies with the
current code, so rule changes are scored without re-running the detectors. Only events inside the
reviewed ``segments`` count. An event within +-3 frames of an ``ignore`` frame (unclear ball,
dead-time bounces) counts neither way.

Candidates for the labels came from permissive ball-track turns plus pipeline events and were
judged from crops (eval/event_sheets.py); see the notes in each file.

    python eval/eval_events_v2.py --set final --tag v0.3
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from surai.pipeline import analyze  # noqa: E402

DATA = Path.home() / "surai-data"
VIDEOS = {
    "val_a0o4": "yame_A0O4_60_360.mp4",
    "dev_hhgn": "yame_HHGnnQ9oJU.mp4",
}
TOL = 3


def video_for(analysis: str) -> Path:
    if analysis in VIDEOS:
        return DATA / "videos" / VIDEOS[analysis]
    for prefix in ("base_", "f_"):
        if analysis.startswith(prefix):
            return DATA / "videos" / (analysis[len(prefix):] + ".mp4")
    raise KeyError(analysis)


def run(analysis: str, tag: str, player_model: str | None = None, event_model: str | None = None,
        lab: dict | None = None) -> dict:
    if lab and "analysis_path" in lab:
        # Label files from eval/label_events.py name the analysis folder and video directly.
        src = Path(lab["analysis_path"]).parent
        out = DATA / "eval" / "ev2" / "runs" / tag / src.name
        out.mkdir(parents=True, exist_ok=True)
        shutil.copy(src / "detections.pkl", out / "detections.pkl")
        return analyze(lab["video_path"], str(out), render=False, reuse=True, log=lambda *a, **k: None,
                       event_model=event_model)
    out = DATA / "eval" / "ev2" / "runs" / tag / analysis
    out.mkdir(parents=True, exist_ok=True)
    if player_model:
        # Fresh detection with another player model (slow); cached in the run folder.
        return analyze(str(video_for(analysis)), str(out), render=False, reuse=(out / "detections.pkl").exists(),
                       player_model=player_model, log=lambda *a, **k: None)
    shutil.copy(DATA / "outputs" / analysis / "detections.pkl", out / "detections.pkl")
    return analyze(str(video_for(analysis)), str(out), render=False, reuse=True, log=lambda *a, **k: None,
                   event_model=event_model)


def score_file(lab: dict, r: dict) -> dict:
    segs = lab["segments"]
    ignore = lab.get("ignore", [])

    def inside(f):
        return any(a <= f < b for a, b in segs)

    covered = None
    if "none" in lab:
        # Candidate-based labels (eval/label_events.py): only frames near a judged candidate are covered.
        covered = [int(f) for f in lab["hit"]] + [int(f) for f in lab["bounce"]] + list(lab["none"])

    def ignored(f):
        if covered is not None and not any(abs(f - g) <= TOL for g in covered):
            return True
        return any(abs(f - g) <= TOL for g in ignore)

    rep = {}
    inout = [0, 0]
    for kind in ("hit", "bounce"):
        if kind not in lab.get("kinds", ["hit", "bounce"]):
            rep[kind] = {"tp": 0, "fp": 0, "fn": 0}
            continue
        gt = sorted(int(f) for f in (lab["hit"] if kind == "hit" else lab["bounce"]))
        pred = [e for e in r["events"] if e["type"] == kind and inside(e["frame"])]
        used, tp, fp = set(), 0, 0
        for e in pred:
            m = [g for g in gt if abs(g - e["frame"]) <= TOL and g not in used]
            if m:
                g = min(m, key=lambda g: abs(g - e["frame"]))
                used.add(g)
                tp += 1
                if kind == "bounce":
                    call = lab["bounce"][str(g)]
                    if call in ("in", "out") and e.get("inside") is not None:
                        inout[0] += int((call == "in") == e["inside"])
                        inout[1] += 1
            elif not ignored(e["frame"]):
                fp += 1
        rep[kind] = {"tp": tp, "fp": fp, "fn": len(gt) - tp}
    rep["inout"] = inout
    return rep


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="final", choices=["final", "tune", "lock", "train", "dev2"])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--event-model", default=None)
    ap.add_argument("--player-model", default=None, help="re-run detection with this player model (nano/small)")
    args = ap.parse_args()
    totals = {"hit": [0, 0, 0], "bounce": [0, 0, 0], "inout": [0, 0]}
    report = {}
    for p in sorted((ROOT / "eval" / "event_review" / "v2" / args.set).glob("*.json")):
        lab = json.load(open(p))
        r = run(lab.get("analysis"), args.tag, args.player_model, args.event_model, lab)
        rep = score_file(lab, r)
        report[p.stem] = rep
        for k in ("hit", "bounce"):
            for i, key in enumerate(("tp", "fp", "fn")):
                totals[k][i] += rep[k][key]
        totals["inout"][0] += rep["inout"][0]
        totals["inout"][1] += rep["inout"][1]
        print(p.stem, rep, flush=True)
    for k in ("hit", "bounce"):
        tp, fp, fn = totals[k]
        pr, rc = tp / max(1, tp + fp), tp / max(1, tp + fn)
        report[k] = {"tp": tp, "fp": fp, "fn": fn, "precision": round(pr, 3), "recall": round(rc, 3),
                     "f1": round(2 * pr * rc / max(1e-9, pr + rc), 3)}
        print(k, report[k])
    c, t = totals["inout"]
    report["inout"] = {"correct": c, "judged": t}
    print("in/out", report["inout"])
    out = DATA / "eval" / "ev2" / "runs" / args.tag / f"report_{args.set}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(report, open(out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
