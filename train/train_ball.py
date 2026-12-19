"""Fine-tune the WASB ball model on the pseudo-labelled dataset from make_ball_dataset.py.

Each sample is 3 consecutive frames; the model predicts one heatmap per frame. The target is a
small disk (radius 2.5 px at 512x288, as in WASB) at the labelled position. Frames without a
confident pseudo label are left out of the loss (unknown), so they are not taught as "no ball";
labelled frames still teach "no ball" everywhere except at the ball. Loss: WASB's weighted BCE.

    python train/train_ball.py --data ~/surai-data/train/ball --out ~/surai-data/weights/wasb_ft.pth.tar \\
        --val-video t_rkjwKQN-8o0 --iters 3000
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from surai import weights  # noqa: E402
from surai.ball import INPUT_H, INPUT_W, MEAN, STD, WASB_CONFIG, AttrDict, pick_device  # noqa: E402
from surai.ball.hrnet import HRNet  # noqa: E402

RADIUS = 2.5


def load_samples(data: Path, videos: list[str]) -> list[tuple[Path, int, list]]:
    samples = []
    for v in videos:
        lab = json.load(open(data / v / "labels.json"))["labels"]
        n = len(lab)
        for s in range(0, n - 2):
            ls = [lab[str(s + k)] for k in range(3)]
            if any(x is not None for x in ls):
                samples.append((data / v, s, ls))
    return samples


def make_target(labels: list, flip: bool) -> tuple[np.ndarray, np.ndarray]:
    yy, xx = np.mgrid[0:INPUT_H, 0:INPUT_W]
    tgt = np.zeros((3, INPUT_H, INPUT_W), np.float32)
    mask = np.zeros((3, 1, 1), np.float32)
    for k, p in enumerate(labels):
        if p is None:
            continue
        x, y = p
        if flip:
            x = INPUT_W - 1 - x
        tgt[k] = ((xx - x) ** 2 + (yy - y) ** 2 <= RADIUS ** 2)
        mask[k] = 1
    return tgt, mask


def load_input(vdir: Path, s: int, flip: bool, jitter: tuple[float, float]) -> np.ndarray:
    chans = []
    a, b = jitter
    for k in range(3):
        img = cv2.imread(str(vdir / f"{s + k:05d}.jpg"))
        if flip:
            img = img[:, ::-1]
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        rgb = np.clip(rgb * a + b, 0, 1)
        chans.append(((rgb - MEAN) / STD).transpose(2, 0, 1))
    return np.concatenate(chans)


def batch(samples, idx, train: bool):
    xs, ts, ms = [], [], []
    for i in idx:
        vdir, s, labels = samples[i]
        flip = train and random.random() < 0.5
        jitter = (random.uniform(0.75, 1.25), random.uniform(-0.08, 0.08)) if train else (1.0, 0.0)
        xs.append(load_input(vdir, s, flip, jitter))
        t, m = make_target(labels, flip)
        ts.append(t)
        ms.append(m)
    return torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ts)), torch.from_numpy(np.stack(ms))


def wbce(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    p = torch.sigmoid(logits).clamp(1e-6, 1 - 1e-6)
    loss = -(((1 - p) ** 2) * target * torch.log(p) + (p ** 2) * (1 - target) * torch.log(1 - p))
    return (loss * mask).sum() / (mask.sum() * INPUT_H * INPUT_W).clamp(min=1)


@torch.no_grad()
def validate(model, samples, device, n_max: int = 400) -> dict:
    model.eval()
    idx = list(range(0, len(samples), max(1, len(samples) // n_max)))[:n_max]
    tp = fp = fn = 0
    losses = []
    for b in range(0, len(idx), 8):
        x, t, m = batch(samples, idx[b:b + 8], False)
        out = model(x.to(device))[0]
        losses.append(float(wbce(out, t.to(device), m.to(device))))
        hm = torch.sigmoid(out).cpu().numpy()
        for j, i in enumerate(idx[b:b + 8]):
            for k, p in enumerate(samples[i][2]):
                h = hm[j, k]
                has = h.max() > 0.5
                if p is None:
                    continue
                if has:
                    y, x = np.unravel_index(h.argmax(), h.shape)
                    if np.hypot(x - p[0], y - p[1]) <= 3:
                        tp += 1
                    else:
                        fp += 1
                        fn += 1
                else:
                    fn += 1
    model.train()
    prec, rec = tp / max(1, tp + fp), tp / max(1, tp + fn)
    return {"loss": round(float(np.mean(losses)), 5), "precision": round(prec, 3), "recall": round(rec, 3),
            "f1": round(2 * prec * rec / max(1e-9, prec + rec), 3)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--val-video", required=True, help="dataset folder held out for validation")
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    data = Path(args.data).expanduser()
    videos = sorted(p.name for p in data.iterdir() if (p / "labels.json").exists())
    train_v = [v for v in videos if v != args.val_video]
    train = load_samples(data, train_v)
    val = load_samples(data, [args.val_video])
    print(f"train videos {len(train_v)}, samples {len(train)}; val samples {len(val)}", flush=True)

    device = pick_device()
    model = HRNet(AttrDict(WASB_CONFIG))
    state = torch.load(weights.wasb_tennis(), map_location="cpu", weights_only=False)
    model.load_state_dict(state.get("model_state_dict", state))
    model.to(device).train()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.iters)

    history = [{"iter": 0, **validate(model, val, device)}]
    print(history[-1], flush=True)
    best = history[-1]["f1"]
    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for it in range(1, args.iters + 1):
        x, t, m = batch(train, random.sample(range(len(train)), args.batch), True)
        out_logits = model(x.to(device))[0]
        loss = wbce(out_logits, t.to(device), m.to(device))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if it % 100 == 0:
            print(f"iter {it} loss {float(loss):.5f} ({(time.time() - t0) / it:.2f} s/iter)", flush=True)
        if it % args.eval_every == 0 or it == args.iters:
            history.append({"iter": it, **validate(model, val, device)})
            print(history[-1], flush=True)
            if history[-1]["f1"] >= best:
                best = history[-1]["f1"]
                torch.save({"model_state_dict": model.state_dict(), "history": history}, out)
                print("saved", out, flush=True)
    json.dump(history, open(out.with_suffix(".history.json"), "w"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
