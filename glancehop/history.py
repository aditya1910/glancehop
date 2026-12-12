"""Calibration history: full calibrations are kept; a short check shifts the latest one to where you sit now."""

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from .classifier import Calibration, profile_from_dict, separations
from .geometry import Screen

FULL = "full"
# Each screen may be off by at most this share of the closest pair's distance, so no screen can pass for another.
FIT_SHARE = 0.5


@dataclass(frozen=True)
class Adjustment:
    calibration: Optional[Calibration]
    offset: tuple[float, ...]
    worst: float
    limit: float


def append_history(path: Path, calibration: Calibration) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = {"kind": FULL, "created_at": calibration.created_at, "scale": list(calibration.scale),
             "screens": [asdict(p) for p in calibration.profiles]}
    with path.open("a") as fh:
        fh.write(json.dumps(entry) + "\n")


def load_history(path: Path) -> list[Calibration]:
    """Full calibrations only; older files also hold short ones, which are too noisy to reuse."""
    if not path.exists():
        return []
    history = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        if raw.get("kind") == FULL:
            profiles = tuple(profile_from_dict(p) for p in raw["screens"])
            history.append(Calibration(profiles, tuple(raw["scale"]), raw.get("created_at", "")))
    return history


def _layout(screens) -> set:
    return {(s.id, tuple(float(v) for v in s.bounds)) for s in screens}


def matching(history: Sequence[Calibration], screens: Sequence[Screen]) -> list[Calibration]:
    """Calibrations made with the same screens in the same positions as now."""
    wanted = _layout(screens)
    return [c for c in history if {(p.screen_id, tuple(float(v) for v in p.bounds)) for p in c.profiles} == wanted]


def _centroids(calibration: Calibration, ids: Sequence[int]) -> np.ndarray:
    by_id = {p.screen_id: p.centroid for p in calibration.profiles}
    return np.asarray([by_id[i] for i in ids], dtype=float)


def shift_to_posture(saved: Calibration, check: Calibration) -> Adjustment:
    """Move every saved screen by the average offset seen in a short check.

    Shape and scale stay from the full calibration. When a screen in the check is too far from its shifted
    saved position, the check does not fit and `calibration` is None.
    """
    ids = [p.screen_id for p in saved.profiles]
    base, now = _centroids(saved, ids), _centroids(check, ids)
    offset = (now - base).mean(axis=0)
    worst = float(np.linalg.norm((now - base - offset) / np.asarray(saved.scale), axis=1).max())
    limit = FIT_SHARE * min(dist for _, _, dist in separations(saved))
    shifted = None
    if worst <= limit:
        profiles = tuple(replace(p, centroid=tuple((np.asarray(p.centroid) + offset).tolist()))
                         for p in saved.profiles)
        shifted = replace(saved, profiles=profiles, created_at=check.created_at)
    return Adjustment(shifted, tuple(offset.tolist()), worst, limit)
