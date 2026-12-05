"""Calibration history: every start calibration is kept, and a quick calibration is combined with recent ones."""

import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Sequence

import numpy as np

from .classifier import Calibration, profile_from_dict
from .geometry import Screen

HISTORY_SIZE = 10


def append_history(path: Path, calibration: Calibration, kind: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = {"kind": kind, "created_at": calibration.created_at, "scale": list(calibration.scale),
             "screens": [asdict(p) for p in calibration.profiles]}
    with path.open("a") as fh:
        fh.write(json.dumps(entry) + "\n")


def load_history(path: Path) -> list[Calibration]:
    if not path.exists():
        return []
    history = []
    for line in path.read_text().splitlines():
        if line.strip():
            raw = json.loads(line)
            profiles = tuple(profile_from_dict(p) for p in raw["screens"])
            history.append(Calibration(profiles, tuple(raw["scale"]), raw.get("created_at", "")))
    return history


def matching(history: Sequence[Calibration], screens: Sequence[Screen]) -> list[Calibration]:
    """Calibrations made with exactly the screens that are connected now."""
    wanted = {s.id for s in screens}
    return [c for c in history if {p.screen_id for p in c.profiles} == wanted]


def _centroids(calibration: Calibration, ids: Sequence[int]) -> np.ndarray:
    by_id = {p.screen_id: p.centroid for p in calibration.profiles}
    return np.asarray([by_id[i] for i in ids], dtype=float)


def combine_calibrations(fresh: Calibration, earlier: Sequence[Calibration], size: int = HISTORY_SIZE) -> Calibration:
    """Where you sit now comes from `fresh`; how far apart the screens look is averaged over recent calibrations.

    Each calibration's shape is its centroids minus their mean. The result is fresh mean + average shape,
    so a fresh calibration with two screens swapped still has the right mean and only 1/size of the shape.
    """
    ids = [p.screen_id for p in fresh.profiles]
    recent = [fresh, *earlier[-(size - 1):]] if size > 1 else [fresh]
    shapes = [c - c.mean(axis=0) for c in (_centroids(cal, ids) for cal in recent)]
    centroids = _centroids(fresh, ids).mean(axis=0) + np.mean(shapes, axis=0)
    scale = np.mean([cal.scale for cal in recent], axis=0)
    profiles = tuple(replace(p, centroid=tuple(c.tolist())) for p, c in zip(fresh.profiles, centroids))
    return replace(fresh, profiles=profiles, scale=tuple(scale.tolist()))
