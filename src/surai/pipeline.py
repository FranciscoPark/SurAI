"""End-to-end analysis: video in, JSON + overlay video + highlights out."""

from __future__ import annotations

import json
import pickle
import time
from dataclasses import asdict
from functools import partial
from pathlib import Path

import numpy as np

from . import __version__, weights
from . import court as court_mod
from . import events as events_mod
from .ball import BallDetector
from .ball import track as ball_track
from .players import SLOTS, PlayerDetector, PlayerTracker, on_court_candidates
from .render import Renderer
from .video import Writer, iter_frames, probe

BALL_BATCH = 4  # triples per WASB forward pass


def analyze(video: str, out_dir: str, start: float = 0.0, duration: float | None = None,
            player_model: str = "medium", player_stride: int = 2, max_fps: float | None = 30.0,
            device: str | None = None,
            ball_weights: str | None = None, render: bool = True, reuse: bool = False, log=None,
            event_model: str | None = None) -> dict:
    log = log or partial(print, flush=True)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    info = probe(video, start, duration, max_fps)
    log(f"video: {info.width}x{info.height} @ {info.source_fps:.2f} fps, analysing {info.n_frames} frames "
        f"at {info.fps:.2f} fps ({info.duration:.1f}s)")
    timing = {}

    cache = out / "detections.pkl"
    if reuse and cache.exists():
        log("reusing detections from " + str(cache))
        with open(cache, "rb") as f:
            segments, players, ball_cands, timing = pickle.load(f)
        n = len(players)
        courts = court_mod.per_frame(segments, info.n_frames)[:n]
    else:
        t0 = time.time()
        log("1/4 court detection")
        segments = court_mod.track(info, log=log)
        courts = court_mod.per_frame(segments, info.n_frames)
        timing["court_s"] = time.time() - t0

        t0 = time.time()
        log("2/4 players and ball")
        pdet = PlayerDetector(player_model, device=None if device in (None, "auto") else device)
        bdet = BallDetector(weights.wasb_tennis(ball_weights), device=device)
        tracker = PlayerTracker()
        players: list[dict] = []
        ball_cands: list[list] = []
        triple: list[np.ndarray] = []
        batch: list[list[np.ndarray]] = []
        last_players = {s: None for s in SLOTS}

        def flush_ball() -> None:
            for hms in bdet.heatmaps_batch(batch):
                ball_cands.extend(bdet.candidates(hm, (info.height, info.width)) for hm in hms)
            batch.clear()

        n_seen = 0
        for i, frame in iter_frames(info):
            n_seen += 1
            c = courts[i]
            if c is None:
                tracker = PlayerTracker()
                last_players = {s: None for s in SLOTS}
            elif i % player_stride == 0:
                boxes, scores = pdet(frame)
                last_players = tracker.update(on_court_candidates(boxes, scores, c.H_inv))
            players.append(dict(last_players))
            triple.append(frame)
            if len(triple) == 3:
                batch.append(triple)
                triple = []
                if len(batch) == BALL_BATCH:
                    flush_ball()
            if n_seen % 300 == 0:
                log(f"  {n_seen}/{info.n_frames} frames ({n_seen / (time.time() - t0):.1f} fps)")
        if batch:
            flush_ball()
        ball_cands += [[] for _ in triple]
        n = len(players)
        courts = courts[:n]
        timing["detect_s"] = time.time() - t0
        with open(cache, "wb") as f:
            pickle.dump((segments, players, ball_cands, timing), f)

    t0 = time.time()
    log("3/4 ball track, events, rallies")
    max_step = 0.12 * info.width * 30.0 / info.fps
    raw = ball_track.select(ball_track.suppress_static(ball_cands[:n]), max_step)
    ball_xy, interp = ball_track.clean(raw, max_step, static_frames=int(round(0.5 * info.fps)),
                                       static_px=0.008 * info.width)
    for k in range(n):  # no court -> no analysis for that frame
        if courts[k] is None:
            ball_xy[k] = np.nan
    evs = events_mod.detect_events(ball_xy, players, courts, info.height, info.fps)
    rallies = events_mod.detect_rallies(evs, info.fps, n)
    result = _build_result(info, segments, players, ball_xy, interp, evs, rallies, n)
    if event_model:
        from . import event_model as em

        refined = em.refine(result, video, em.load(event_model))
        evs = [events_mod.Event(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in e.items()
                                   if k != "time_s"}) for e in refined]
        rallies = events_mod.detect_rallies(evs, info.fps, n)
        result = _build_result(info, segments, players, ball_xy, interp, evs, rallies, n)
    timing["events_s"] = time.time() - t0

    if render:
        t0 = time.time()
        log("4/4 rendering")
        _render(info, out, courts, players, ball_xy, evs, rallies, n)
        timing["render_s"] = time.time() - t0
    result["timing"] = {k: round(v, 1) for k, v in timing.items()}
    result["timing"]["processing_fps"] = round(n / max(1e-6, timing["detect_s"]), 2)
    (out / "analysis.json").write_text(json.dumps(result, ensure_ascii=False, indent=1, default=_json_default))
    log(f"done: {out / 'analysis.json'}")
    return result


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o).__name__)


def _build_result(info, segments, players, ball_xy, interp, evs, rallies, n) -> dict:
    fps = info.fps
    court_json = []
    for seg in segments:
        d = {"start_frame": seg.start, "end_frame": min(seg.end, n), "found": seg.fit is not None}
        if seg.fit is not None:
            d["score"] = round(seg.fit.score, 3)
            d["homography_court_to_image"] = np.round(seg.fit.H, 6).tolist()
            d["corners_image"] = np.round(court_mod.model.project(seg.fit.H, court_mod.model.CORNERS), 1).tolist()
        court_json.append(d)

    players_json = {}
    for slot in SLOTS:
        rows = []
        for f, p in enumerate(players):
            d = p.get(slot)
            if d is not None:
                rows.append([f, *np.round(d.box, 1).tolist(), *np.round(d.court, 2).tolist()])
        players_json[slot] = {"side": slot.split("_")[0], "columns": ["frame", "x1", "y1", "x2", "y2",
                                                                       "court_x", "court_y"], "rows": rows}

    ball_rows = [[f, round(float(ball_xy[f, 0]), 1), round(float(ball_xy[f, 1]), 1), int(interp[f])]
                 for f in range(n) if not np.isnan(ball_xy[f, 0])]
    ev_json = []
    for e in evs:
        d = asdict(e)
        d["time_s"] = round(e.frame / fps, 3)
        ev_json.append(d)
    rally_json = [{**asdict(r), "start_s": round(r.start / fps, 2), "end_s": round(r.end / fps, 2)} for r in rallies]

    in_rally = np.zeros(n, bool)
    for r in rallies:
        in_rally[r.start:r.end] = True
    shots = [e for e in evs if e.type == "hit" and in_rally[e.frame] and (e.speed_kmh or 0) >= 30]
    stats = {"rallies": len(rallies), "rally_shots": len(shots),
             "rally_bounces": sum(e.type == "bounce" and in_rally[e.frame] for e in evs),
             "hits_all": sum(e.type == "hit" for e in evs), "bounces_all": sum(e.type == "bounce" for e in evs),
             "ball_visible_ratio": round(len(ball_rows) / max(1, n), 3),
             "court_found_ratio": round(sum((min(s.end, n) - s.start) for s in segments if s.fit) / max(1, n), 3),
             "players": {}}
    step = max(1, int(round(fps / 2)))  # positions are sampled every 0.5 s to suppress box jitter
    for slot in SLOTS:
        rows = players_json[slot]["rows"]
        by_frame = {r[0]: (r[5], r[6]) for r in rows}
        dist = 0.0
        for r in rallies:
            pts = []
            for f0 in range(r.start, r.end, step):
                window = [by_frame[f] for f in range(f0, min(f0 + step, r.end)) if f in by_frame]
                if window:
                    pts.append(np.median(np.array(window), axis=0))
            for a, b in zip(pts[:-1], pts[1:]):
                d = float(np.hypot(*(b - a)))
                if d < 5.0:  # > 10 m/s is a tracking jump, not running
                    dist += d
        stats["players"][slot] = {"seen_ratio": round(len(rows) / max(1, n), 3),
                                  "rally_distance_m": round(dist, 1),
                                  "rally_shots": sum(e.player == slot for e in shots)}
    return {
        "version": __version__,
        "video": {"path": Path(info.path).name, "fps": fps, "width": info.width, "height": info.height,
                  "start_s": round(info.start_frame / info.source_fps, 3), "frames": n,
                  "source_fps": info.source_fps, "frame_step": info.step},
        "coordinates": "court metres: x across (0 = left doubles line seen from camera, 10.97 = right), "
                       "y along (0 = far baseline, 23.77 = near baseline); frames are relative to start_s",
        "court": court_json, "players": players_json,
        "ball": {"columns": ["frame", "x", "y", "interpolated"], "rows": ball_rows},
        "events": ev_json, "rallies": rally_json, "stats": stats,
    }


def _render(info, out: Path, courts, players, ball_xy, evs, rallies, n) -> None:
    r = Renderer((info.height, info.width), info.fps)
    size = (info.width, info.height)
    overlay = Writer(out / "overlay.mp4", info.fps, size)
    highlights = Writer(out / "highlights.mp4", info.fps, size)
    rally_of = {}
    for k, ra in enumerate(rallies):
        for f in range(ra.start, ra.end):
            rally_of[f] = k
    best = max(range(len(rallies)), key=lambda k: rallies[k].hits + rallies[k].bounces) if rallies else None
    preview_frame = (rallies[best].start + rallies[best].end) // 2 if best is not None else n // 2
    for i, frame in iter_frames(info):
        if i >= n:
            break
        k = rally_of.get(i)
        label = f"rally {k + 1}  hits {rallies[k].hits}  bounces {rallies[k].bounces}" if k is not None else None
        img = r.frame(frame, i, courts[i], players[i], ball_xy, evs, label)
        overlay.write(img)
        if k is not None:
            highlights.write(img)
        if i == preview_frame:
            import cv2

            cv2.imwrite(str(out / "preview.jpg"), img)
    overlay.close()
    highlights.close()
