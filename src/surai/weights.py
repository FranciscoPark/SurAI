"""Download and cache pretrained weights outside the repository.

Weights are never committed. The cache directory is ``$SURAI_CACHE`` or ``~/.cache/surai``.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

# WASB tennis model from nttcom/WASB-SBDT MODEL_ZOO.md (code MIT; see docs/THIRD_PARTY.md
# for the training-data caveat).
WASB_TENNIS = {
    "file": "wasb_tennis_best.pth.tar",
    "gdrive_id": "14AeyIOCQ2UaQmbZLNQJa1H_eSwxUXk7z",
    "sha256": "9d391239ab10c733f8e5bfadf16ab72838e7a8ebc88e8ae2038501c03d42b4bb",
}


def cache_dir() -> Path:
    d = Path(os.environ.get("SURAI_CACHE", Path.home() / ".cache" / "surai"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def wasb_tennis(path: str | None = None) -> str:
    """Return a local path to the WASB tennis weights, downloading them on first use."""
    if path:
        return path
    target = cache_dir() / WASB_TENNIS["file"]
    if not target.exists():
        import gdown

        print(f"downloading WASB tennis weights to {target}")
        gdown.download(id=WASB_TENNIS["gdrive_id"], output=str(target), quiet=True)
        if not target.exists():
            raise RuntimeError("WASB weight download failed; pass --ball-weights with a local file")
    digest = _sha256(target)
    if digest != WASB_TENNIS["sha256"]:
        print(f"warning: WASB weights checksum {digest[:12]}... differs from the recorded one")
    return str(target)
