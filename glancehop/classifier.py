import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Optional, Sequence

import numpy as np

from .errors import CalibrationError
from .features import FEATURE_NAMES
from .geometry import Bounds, Screen

SCHEMA_VERSION = 1
MIN_SCALE = 1e-3


@dataclass(frozen=True)
class ScreenProfile:
    screen_id: int
    name: str
    bounds: Bounds
    centroid: tuple[float, ...]
    samples: int


@dataclass(frozen=True)
class Calibration:
    profiles: tuple[ScreenProfile, ...]
    scale: tuple[float, ...]
    created_at: str = ""


@dataclass(frozen=True)
class Classification:
    screen_id: int
    distance: float


def fit(samples: Mapping[Screen, Sequence[np.ndarray]]) -> Calibration:
    """One centroid per screen. Features are scaled by the pooled within-screen spread."""
    if len(samples) < 2:
        raise CalibrationError("GlanceHop needs at least two screens.")
    profiles, deviations = [], []
    for screen, rows in samples.items():
        arr = np.asarray(rows, dtype=float)
        if arr.ndim != 2 or len(arr) == 0:
            raise CalibrationError(f"No samples for {screen.name}.")
        mean = arr.mean(axis=0)
        deviations.append(arr - mean)
        profiles.append(ScreenProfile(screen.id, screen.name, screen.bounds, tuple(mean.tolist()), len(arr)))
    scale = np.maximum(np.concatenate(deviations).std(axis=0), MIN_SCALE)
    created = datetime.now(timezone.utc).isoformat(timespec="seconds")
    return Calibration(tuple(profiles), tuple(scale.tolist()), created)


class NearestCentroid:
    def __init__(self, calibration: Calibration, max_distance: Optional[float] = 8.0, margin: float = 0.5):
        self._ids = [p.screen_id for p in calibration.profiles]
        self._scale = np.asarray(calibration.scale, dtype=float)
        self._centroids = np.asarray([p.centroid for p in calibration.profiles], dtype=float) / self._scale
        self._max_distance = max_distance
        self._margin = margin

    def classify(self, features, prefer: Optional[int] = None,
                 use: Optional[Sequence[str]] = None) -> Optional[Classification]:
        """Nearest screen, or None when the gaze is far from every screen (desk, phone, away).

        `prefer` (the current gaze screen) wins unless another screen is closer by `margin`.
        `use` limits the distance to some features (for example when a hand covers the face).
        """
        dists = self._distances(features, use)
        best = int(np.argmin(dists))
        if self._max_distance is not None and dists[best] > self._max_distance:
            return None
        if prefer in self._ids:
            kept = self._ids.index(prefer)
            if dists[kept] - dists[best] < self._margin:
                best = kept
        return Classification(self._ids[best], float(dists[best]))

    def distances(self, features, use: Optional[Sequence[str]] = None) -> dict[int, float]:
        return {sid: float(d) for sid, d in zip(self._ids, self._distances(features, use))}

    def _distances(self, features, use: Optional[Sequence[str]] = None) -> np.ndarray:
        diff = self._centroids - np.asarray(features, dtype=float) / self._scale
        if use is not None:
            diff = diff[:, [FEATURE_NAMES.index(name) for name in use]]
        return np.linalg.norm(diff, axis=1)


def separations(calibration: Calibration) -> list[tuple[str, str, float]]:
    """Distance between each pair of screen centroids, in scaled units."""
    scale = np.asarray(calibration.scale, dtype=float)
    profiles = calibration.profiles
    result = []
    for i, a in enumerate(profiles):
        for b in profiles[i + 1:]:
            dist = float(np.linalg.norm((np.asarray(a.centroid) - np.asarray(b.centroid)) / scale))
            result.append((a.name, b.name, dist))
    return result


def accuracy_by_screen(calibration: Calibration, samples: Mapping[Screen, Sequence[np.ndarray]]) -> dict[str, float]:
    clf = NearestCentroid(calibration, max_distance=None)
    result = {}
    for screen, rows in samples.items():
        hits = sum(1 for row in rows if clf.classify(row).screen_id == screen.id)
        result[screen.name] = hits / len(rows) if rows else 0.0
    return result


def save_calibration(calibration: Calibration, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "version": SCHEMA_VERSION,
        "created_at": calibration.created_at,
        "feature_names": list(FEATURE_NAMES),
        "scale": list(calibration.scale),
        "screens": [asdict(p) for p in calibration.profiles],
    }
    path.write_text(json.dumps(data, indent=2))
    return path


def profile_from_dict(raw: dict) -> ScreenProfile:
    return ScreenProfile(
        screen_id=int(raw["screen_id"]),
        name=raw["name"],
        bounds=tuple(raw["bounds"]),
        centroid=tuple(raw["centroid"]),
        samples=int(raw["samples"]),
    )


def load_calibration(path: Path) -> Calibration:
    if not path.exists():
        raise CalibrationError(f"No calibration at {path}. Run: python -m glancehop calibrate")
    data = json.loads(path.read_text())
    if data.get("version") != SCHEMA_VERSION or tuple(data.get("feature_names", ())) != FEATURE_NAMES:
        raise CalibrationError("The calibration file is from another version. Run calibrate again.")
    profiles = tuple(profile_from_dict(raw) for raw in data["screens"])
    return Calibration(profiles, tuple(data["scale"]), data.get("created_at", ""))
