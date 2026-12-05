from typing import Callable, Optional, Sequence

from .classifier import NearestCentroid
from .features import HAND_SAFE_FEATURES, HandOnFace, PausedFrame
from .geometry import Point, Screen
from .smoothing import GazeSmoother, JumpFilter
from .trigger import Cursor, WarpController


HAND_DWELL = 0.3


class Pacer:
    """Limits a loop to `fps` iterations per second."""

    def __init__(self, fps: float, clock: Callable[[], float], sleep: Callable[[float], None]):
        self._period = 1.0 / fps
        self._clock = clock
        self._sleep = sleep
        self._next: Optional[float] = None

    def wait(self) -> None:
        now = self._clock()
        if self._next is not None and now < self._next:
            self._sleep(self._next - now)
            now = self._next
        self._next = now + self._period


class DryRunCursor:
    def __init__(self, real: Cursor, out: Callable[[str], None]):
        self._real = real
        self._out = out

    def position(self) -> Point:
        return self._real.position()

    def pressed(self) -> bool:
        return self._real.pressed()

    def warp(self, point: Point) -> None:
        self._out(f"(dry run) would warp to ({point[0]:.0f}, {point[1]:.0f})")


class GazeEngine:
    """Per frame: classify, smooth, hand the gaze screen to the warp controller, print status."""

    def __init__(
        self,
        classifier: NearestCentroid,
        smoother: GazeSmoother,
        controller: WarpController,
        screens: Sequence[Screen],
        status: Callable[[str], None],
        record: Callable[..., None] = lambda *args, **kwargs: None,
    ):
        self._record = record
        self._jumps = JumpFilter()
        self._classifier = classifier
        self._smoother = smoother
        self._controller = controller
        self._names = {s.id: s.name for s in screens}
        self._status = status
        self._last_text = ""

    def set_classifier(self, classifier: NearestCentroid) -> None:
        self._classifier = classifier
        self._smoother.reset()

    def step(self, now: float, features) -> Optional[int]:
        if isinstance(features, PausedFrame):
            self._record(now, features.faces, note=features.reason)
            return self._pause(features.reason)
        if isinstance(features, HandOnFace):
            # The jump filter is skipped: a hand makes the head turn jumpy, and yaw is not used here.
            return self._decide(now, features.features, HAND_SAFE_FEATURES, HAND_DWELL)
        if features is not None and not self._jumps.accept(now, features):
            self._record(now, 1, features, note="jump ignored")
            return self._smoother.stable
        return self._decide(now, features)

    def _decide(self, now: float, features, use=None, dwell: Optional[float] = None) -> Optional[int]:
        result = self._classifier.classify(features, self._smoother.stable, use) if features is not None else None
        raw = result.screen_id if result else None
        stable = self._smoother.update(now, raw, dwell)
        self._controller.set_gaze(stable)
        self._record_frame(now, features, raw, stable, use)
        self._show(features is not None, raw, stable, " (hand on face)" if use else "")
        return stable

    def _record_frame(self, now: float, features, raw: Optional[int], stable: Optional[int], use) -> None:
        if features is None:
            self._record(now, 0, stable=stable)
        else:
            self._record(now, 1, features, self._classifier.distances(features, use), raw, stable,
                         note="hand on face" if use else "")

    def _pause(self, reason: str) -> None:
        # Another person in view: their gaze must never move the cursor.
        self._smoother.reset()
        self._controller.set_gaze(None)
        self._emit(f"gaze: paused ({reason})")
        return None

    def _show(self, has_face: bool, raw: Optional[int], stable: Optional[int], suffix: str = "") -> None:
        raw_text = self._names.get(raw, "away") if has_face else "no face"
        self._emit(f"gaze: {self._names.get(stable, '-'):<24} frame: {raw_text}{suffix}")

    def _emit(self, text: str) -> None:
        if text != self._last_text:
            self._status(text)
            self._last_text = text


class BreakWatcher:
    """Detects a face coming back after more than `break_after` seconds with no face in view."""

    def __init__(self, break_after: float, now: float):
        self.break_after = break_after
        self._last_seen = now
        self._on_break = False

    def update(self, now: float, features) -> bool:
        if features is None:
            self._on_break = self._on_break or now - self._last_seen > self.break_after
            return False
        returned = self._on_break
        self._on_break = False
        self._last_seen = now
        return returned


def run_loop(engine: GazeEngine, read_features, clock: Callable[[], float],
             should_stop: Callable[[], bool] = lambda: False,
             interrupt: Callable[[float, object], bool] = lambda now, features: False) -> None:
    """`interrupt` can take over a frame (for example to recalibrate); then the engine skips it."""
    while not should_stop():
        features = read_features()
        now = clock()
        if not interrupt(now, features):
            engine.step(now, features)
