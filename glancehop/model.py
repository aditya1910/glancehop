import shutil
import ssl
import urllib.request
from pathlib import Path
from typing import Callable

import certifi

from .errors import GlanceHopError

_BASE = "https://storage.googleapis.com/mediapipe-models"
MODELS = {
    "face": ("face_landmarker.task", f"{_BASE}/face_landmarker/face_landmarker/float16/1/face_landmarker.task"),
    "hand": ("hand_landmarker.task", f"{_BASE}/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"),
}


def _download(url: str, dest: Path) -> None:
    # python.org builds ship without CA certificates, so use certifi's bundle.
    context = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen(url, context=context) as response, dest.open("wb") as fh:
        shutil.copyfileobj(response, fh)


def model_path(home: Path, kind: str = "face") -> Path:
    return home / "models" / MODELS[kind][0]


def ensure_model(home: Path, kind: str = "face", download=_download,
                 out: Callable[[str], None] = print) -> Path:
    path = model_path(home, kind)
    if path.exists():
        return path
    url = MODELS[kind][1]
    path.parent.mkdir(parents=True, exist_ok=True)
    out(f"Downloading the {kind} model to {path} ...")
    partial = path.with_suffix(".part")
    try:
        download(url, partial)
    except OSError as exc:
        raise GlanceHopError(f"Model download failed ({exc}). Download it by hand:\n  curl -L -o {path} {url}") from exc
    partial.rename(path)
    return path
