"""Per-frame CSV log for `run --debug`: features, distance to each screen, and decisions."""

import csv
from datetime import datetime
from pathlib import Path
from typing import Callable, Mapping, Optional, Sequence

from .features import FEATURE_NAMES
from .geometry import Screen

FLUSH_EVERY = 30


def debug_log_path(home: Path, now: Optional[datetime] = None) -> Path:
    stamp = (now or datetime.now()).strftime("%Y%m%d-%H%M%S")
    return home / "debug" / f"run-{stamp}.csv"


class DebugLog:
    def __init__(self, path: Path, screens: Sequence[Screen], clock: Callable[[], float]):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._names = {s.id: s.name for s in screens}
        self._clock = clock
        self._start = clock()
        self._file = path.open("w", newline="")
        fields = ["t", "faces", *FEATURE_NAMES, *(f"d:{s.name}" for s in screens), "raw", "stable", "event"]
        self._writer = csv.DictWriter(self._file, fieldnames=fields)
        self._writer.writeheader()
        self._rows = 0

    def frame(self, now: float, faces: int, features=None, distances: Optional[Mapping[int, float]] = None,
              raw: Optional[int] = None, stable: Optional[int] = None, note: str = "") -> None:
        row = {"t": f"{now - self._start:.3f}", "faces": faces,
               "raw": self._names.get(raw, ""), "stable": self._names.get(stable, ""), "event": note}
        if features is not None:
            row.update({name: f"{value:.4f}" for name, value in zip(FEATURE_NAMES, features)})
        for screen_id, dist in (distances or {}).items():
            row[f"d:{self._names[screen_id]}"] = f"{dist:.2f}"
        self._write(row)

    def event(self, text: str) -> None:
        self._write({"t": f"{self._clock() - self._start:.3f}", "event": text})

    def _write(self, row: dict) -> None:
        self._writer.writerow(row)
        self._rows += 1
        if self._rows % FLUSH_EVERY == 0:
            self._file.flush()

    def close(self) -> None:
        self._file.close()


class NullDebugLog:
    path = None

    def frame(self, *args, **kwargs) -> None:
        pass

    def event(self, text: str) -> None:
        pass

    def close(self) -> None:
        pass
