"""Ball detection with the WASB model (HRNet, 3 frames in -> 3 heatmaps out)."""

from __future__ import annotations

import cv2
import numpy as np

from .hrnet import HRNet

INPUT_W, INPUT_H = 512, 288
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)

# configs/model/wasb.yaml from nttcom/WASB-SBDT
WASB_CONFIG = {
    "name": "hrnet", "frames_in": 3, "frames_out": 3, "inp_height": INPUT_H, "inp_width": INPUT_W,
    "out_height": INPUT_H, "out_width": INPUT_W, "rgb_diff": False, "out_scales": [0],
    "MODEL": {
        "EXTRA": {
            "FINAL_CONV_KERNEL": 1, "PRETRAINED_LAYERS": ["*"],
            "STEM": {"INPLANES": 64, "STRIDES": [1, 1]},
            "STAGE1": {"NUM_MODULES": 1, "NUM_BRANCHES": 1, "BLOCK": "BOTTLENECK", "NUM_BLOCKS": [1],
                       "NUM_CHANNELS": [32], "FUSE_METHOD": "SUM"},
            "STAGE2": {"NUM_MODULES": 1, "NUM_BRANCHES": 2, "BLOCK": "BASIC", "NUM_BLOCKS": [2, 2],
                       "NUM_CHANNELS": [16, 32], "FUSE_METHOD": "SUM"},
            "STAGE3": {"NUM_MODULES": 1, "NUM_BRANCHES": 3, "BLOCK": "BASIC", "NUM_BLOCKS": [2, 2, 2],
                       "NUM_CHANNELS": [16, 32, 64], "FUSE_METHOD": "SUM"},
            "STAGE4": {"NUM_MODULES": 1, "NUM_BRANCHES": 4, "BLOCK": "BASIC", "NUM_BLOCKS": [2, 2, 2, 2],
                       "NUM_CHANNELS": [16, 32, 64, 128], "FUSE_METHOD": "SUM"},
            "DECONV": {"NUM_DECONVS": 0, "KERNEL_SIZE": [], "NUM_BASIC_BLOCKS": 2},
        },
        "INIT_WEIGHTS": True,
    },
}


class AttrDict(dict):
    """dict that also allows attribute access (the vendored HRNet uses both styles)."""

    def __init__(self, d: dict):
        super().__init__({k: AttrDict(v) if isinstance(v, dict) else v for k, v in d.items()})

    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError as e:
            raise AttributeError(k) from e


def pick_device(device: str | None = None) -> str:
    import torch

    if device and device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class BallDetector:
    """Runs WASB on non-overlapping triples of frames and returns ball candidates per frame."""

    def __init__(self, weights: str, device: str | None = None, threshold: float = 0.5):
        import torch

        self.torch = torch
        self.device = pick_device(device)
        self.model = HRNet(AttrDict(WASB_CONFIG))
        state = torch.load(weights, map_location="cpu", weights_only=False)
        self.model.load_state_dict(state.get("model_state_dict", state))
        self.model.eval().to(self.device)
        self.threshold = threshold

    def _prep(self, frame: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(cv2.resize(frame, (INPUT_W, INPUT_H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        return ((rgb.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)

    def heatmaps(self, frames: list[np.ndarray]) -> np.ndarray:
        """3 BGR frames -> (3, INPUT_H, INPUT_W) probabilities."""
        return self.heatmaps_batch([frames])[0]

    def heatmaps_batch(self, triples: list[list[np.ndarray]]) -> np.ndarray:
        """Several triples of BGR frames -> (B, 3, INPUT_H, INPUT_W) probabilities (faster than one by one)."""
        x = np.stack([np.concatenate([self._prep(f) for f in t]) for t in triples])
        with self.torch.no_grad():
            out = self.model(self.torch.from_numpy(x).to(self.device))
        return out[0].sigmoid().float().cpu().numpy()

    def candidates(self, hm: np.ndarray, frame_shape: tuple[int, int]) -> list[tuple[float, float, float]]:
        """Blob centres above threshold as (x, y, score) in original pixel coordinates."""
        h, w = frame_shape
        if hm.max() < self.threshold:
            return []
        binary = (hm > self.threshold).astype(np.uint8)
        n, labels = cv2.connectedComponents(binary)
        out = []
        for k in range(1, n):
            ys, xs = np.nonzero(labels == k)
            ws = hm[ys, xs]
            x = float((xs * ws).sum() / ws.sum()) * w / INPUT_W
            y = float((ys * ws).sum() / ws.sum()) * h / INPUT_H
            out.append((x, y, float(ws.max())))
        return sorted(out, key=lambda c: -c[2])[:5]
