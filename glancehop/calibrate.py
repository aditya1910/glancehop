from typing import Callable, Optional, Sequence

import numpy as np

from .classifier import Calibration, accuracy_by_screen, fit, separations
from .errors import CalibrationError
from .features import HandOnFace, PausedFrame
from .geometry import Screen
from .trigger import Cursor

FeatureReader = Callable[[], Optional[np.ndarray]]
GOOD_ACCURACY = 0.9
GOOD_SEPARATION = 4.0
SETTLE_SHARE = 0.45
MAX_SETTLE = 3.0


def collect(read_features: FeatureReader, clock: Callable[[], float], seconds: float) -> list[np.ndarray]:
    end = clock() + seconds
    rows = []
    while clock() < end:
        features = read_features()
        if features is not None and not isinstance(features, (PausedFrame, HandOnFace)):
            rows.append(features)
    return rows


def calibrate_screens(
    screens: Sequence[Screen],
    read_features: FeatureReader,
    cursor: Cursor,
    clock: Callable[[], float],
    out: Callable[[str], None] = print,
    total_seconds: float = 30.0,
    min_samples: int = 8,
    announce: Callable[[str], None] = lambda _: None,
    report: bool = True,
) -> Calibration:
    """Split `total_seconds` over the screens: part to turn and settle, the rest to record samples."""
    per_screen = total_seconds / len(screens)
    settle = min(per_screen * SETTLE_SHARE, MAX_SETTLE)
    names = spoken_names(screens)
    samples = {}
    for index, screen in enumerate(screens, start=1):
        cursor.warp(screen.centre)
        announce(f"Look at {names[screen.id]}")
        out(f"[{index}/{len(screens)}] Look at {names[screen.id]} ({screen.name}). The cursor is in its centre.")
        collect(read_features, clock, settle)
        rows = collect(read_features, clock, per_screen - settle)
        if len(rows) < min_samples:
            raise CalibrationError(
                f"Only {len(rows)} face samples on {screen.name}. "
                "Check Camera access for your terminal, the lighting, and that only your face is in view."
            )
        out(f"      {len(rows)} samples")
        samples[screen] = rows
    announce("Calibration done")
    calibration = fit(samples)
    if report:
        report_quality(calibration, samples, out)
    return calibration


def spoken_names(screens: Sequence[Screen]) -> dict[int, str]:
    """Names like "the laptop" and "the left monitor", from the macOS display arrangement."""
    names = {}
    externals = []
    for screen in screens:
        if screen.name.lower().startswith("built-in"):
            names[screen.id] = "the laptop"
        else:
            externals.append(screen)
    ordered, labels = _external_labels(externals)
    names.update({screen.id: label for screen, label in zip(ordered, labels)})
    return names


def _external_labels(externals: list[Screen]) -> tuple[list[Screen], list[str]]:
    if len(externals) <= 1:
        return externals, ["the monitor"] * len(externals)
    if len(externals) == 2 and _stacked(*externals):
        return sorted(externals, key=lambda s: s.centre[1]), ["the top monitor", "the bottom monitor"]
    ordered = sorted(externals, key=lambda s: s.centre[0])
    if len(ordered) == 2:
        return ordered, ["the left monitor", "the right monitor"]
    if len(ordered) == 3:
        return ordered, ["the left monitor", "the middle monitor", "the right monitor"]
    return ordered, [f"monitor {i} from the left" for i in range(1, len(ordered) + 1)]


def _stacked(a: Screen, b: Screen) -> bool:
    return abs(a.centre[1] - b.centre[1]) > abs(a.centre[0] - b.centre[0])


def report_quality(calibration: Calibration, samples, out: Callable[[str], None]) -> None:
    accuracy = accuracy_by_screen(calibration, samples)
    for name, value in accuracy.items():
        out(f"  {name}: {value:.0%} of samples match")
    pairs = separations(calibration)
    for name_a, name_b, dist in pairs:
        out(f"  {name_a} vs {name_b}: {dist:.1f} apart (want {GOOD_SEPARATION:.0f}+)")
    too_close = min(dist for _, _, dist in pairs) < GOOD_SEPARATION
    if too_close or min(accuracy.values()) < GOOD_ACCURACY:
        out("Warning: some screens look alike to the camera, so the cursor may jump between them."
            " Calibrate again and turn your head a little towards each screen, not only your eyes.")
