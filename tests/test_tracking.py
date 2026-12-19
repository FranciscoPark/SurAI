import numpy as np

from surai.ball import track
from surai.court import model
from surai.events import Event, detect_events, detect_rallies
from surai.players import SLOTS, Detection, PlayerTracker


class FakeCourt:
    def __init__(self, H):
        self.H = H
        self.H_inv = np.linalg.inv(H)


def test_select_prefers_continuity_and_clean_removes_outliers():
    n = 60
    path = np.stack([np.linspace(100, 700, n), 300 + 100 * np.sin(np.linspace(0, 3, n))], axis=1)
    cands = [[(x, y, 0.7)] for x, y in path]
    cands[20] = [(1200.0, 50.0, 0.75), (path[20, 0] + 1, path[20, 1], 0.6)]  # distractor with higher score
    cands[30] = []  # missed frame
    cands[40] = [(5.0, 5.0, 0.9)]  # far outlier
    raw = track.select(cands, max_step=60)
    assert abs(raw[20, 0] - path[20, 0]) < 3
    xy, interp = track.clean(raw, max_step=60)
    assert interp[30] and abs(xy[30, 0] - path[30, 0]) < 5
    assert np.nanmax(np.abs(xy[:, 0] - path[:, 0])) < 15


def test_clean_drops_static_blob():
    n = 40
    raw = np.full((n, 3), np.nan)
    raw[:, 0], raw[:, 1], raw[:, 2] = 400.0, 100.0, 0.9  # a logo that never moves
    xy, _ = track.clean(raw, max_step=60, static_frames=15, static_px=5)
    assert np.isnan(xy[:, 0]).all()


def _det(x, y, box):
    return Detection(np.array(box, float), 0.9, np.array([x, y], float))


def test_player_tracker_keeps_slots():
    t = PlayerTracker()
    a = t.update([_det(3, 3, [0, 0, 10, 20]), _det(8, 4, [20, 0, 30, 20]),
                  _det(3, 20, [0, 50, 10, 70]), _det(8, 21, [20, 50, 30, 70])])
    assert set(a) == set(SLOTS)
    first = {s: d.court.copy() for s, d in a.items()}
    # Players move a little and the detector returns them in a different order.
    b = t.update([_det(8.3, 21, [20, 50, 30, 70]), _det(3.2, 3.1, [0, 0, 10, 20]),
                  _det(2.9, 20.2, [0, 50, 10, 70]), _det(7.8, 4.2, [20, 0, 30, 20])])
    for s in SLOTS:
        assert np.linalg.norm(b[s].court - first[s]) < 1.0


def test_events_hit_and_bounce():
    fps, n = 30.0, 60
    H = np.array([[50.0, 0, 100], [0, 25.0, 50], [0, 0, 1]])  # simple top-down camera
    courts = [FakeCourt(H)] * n
    xy = np.full((n, 2), np.nan)
    # Ball flies down-screen from a player at (400, 100), bounces at frame 30, rises, then reaches the
    # near player at frame 50 who hits it back.
    for f in range(0, 31):
        xy[f] = (400, 100 + f * 10)
    for f in range(31, 51):
        xy[f] = (400 + (f - 30) * 4, 400 - (f - 30) * 3)
    for f in range(51, n):
        xy[f] = (480 - (f - 50) * 6, 340 - (f - 50) * 12)
    near_box = Detection(np.array([475, 300, 545, 450], float), 0.9, np.array([7.0, 18.0]))
    players = [{"near_1": near_box} for _ in range(n)]
    evs = detect_events(xy, players, courts, frame_height=720, fps=fps)
    types = [(e.type, e.frame) for e in evs]
    assert any(t == "bounce" and abs(f - 30) <= 2 for t, f in types), types
    assert any(t == "hit" and abs(f - 50) <= 2 for t, f in types), types
    bounce = next(e for e in evs if e.type == "bounce")
    assert bounce.inside is True and 0 <= bounce.court[0] <= model.WIDTH
    hit = next(e for e in evs if e.type == "hit")
    assert hit.speed_kmh is not None and hit.speed_kmh > 0


def test_rallies_chain_alternating_fast_shots():
    fps = 30.0

    def hit(f, player, speed=80.0):
        return Event("hit", f, (0.0, 0.0), player=player, speed_kmh=speed)

    evs = [
        hit(0, "near_1", 10), hit(40, "far_1", 10),  # gentle feeds between points: ignored
        hit(300, "near_1"), hit(340, "far_2"), hit(380, "near_2"), hit(385, "near_2"),  # duplicate
        hit(420, "far_1"),
        hit(900, "far_1"), hit(940, "near_1"),  # next point
        hit(1500, "near_2"),  # lone shot: not a rally
    ]
    rallies = detect_rallies(evs, fps, 2000)
    assert [(r.hits) for r in rallies] == [4, 2]
    assert rallies[0].start < 300 < 420 < rallies[0].end <= 900


def test_suppress_static_lets_the_ball_win():
    n = 60
    path = [(100 + 10 * f, 300 - 2 * f) for f in range(n)]
    # A scoreboard spot fires in every frame with a higher score than the ball.
    cands = [[(900.0, 60.0, 0.95), (x, y, 0.6)] for x, y in path]
    kept = track.suppress_static(cands)
    assert all(len(cs) == 1 and cs[0][0] != 900.0 for cs in kept)
    raw = track.select(kept, max_step=60)
    assert np.nanmax(np.abs(raw[:, 0] - np.array([p[0] for p in path]))) < 1
