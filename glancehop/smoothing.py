import math
from collections import Counter, deque
from typing import Optional


class GazeSmoother:
    """Turns noisy per-frame screen labels into a stable gaze screen.

    A label becomes the candidate when it holds `min_share` of the frames in the last `window`
    seconds. The candidate becomes the gaze screen after it stays the candidate for `dwell` seconds.
    With no face for `stale_after` seconds the gaze screen is None.
    """

    def __init__(self, window: float = 0.15, dwell: float = 0.1, min_share: float = 0.6, stale_after: float = 1.0):
        self.window = window
        self.dwell = dwell
        self.min_share = min_share
        self.stale_after = stale_after
        self._frames: deque = deque()
        self._stable: Optional[int] = None
        self._candidate: Optional[int] = None
        self._candidate_since = 0.0
        self._last_face: Optional[float] = None

    @property
    def stable(self) -> Optional[int]:
        return self._stable

    def reset(self) -> None:
        self._frames.clear()
        self._stable = None
        self._candidate = None
        self._last_face = None

    def update(self, now: float, label: Optional[int], dwell: Optional[float] = None) -> Optional[int]:
        if label is not None:
            self._last_face = now
        self._frames.append((now, label))
        while self._frames and now - self._frames[0][0] > self.window:
            self._frames.popleft()
        if self._last_face is None or now - self._last_face > self.stale_after:
            self._stable = None
            self._candidate = None
            return None
        self._track_candidate(now, self._majority(), dwell or self.dwell)
        return self._stable

    def _majority(self) -> Optional[int]:
        counts = Counter(label for _, label in self._frames if label is not None)
        if not counts:
            return None
        label, count = counts.most_common(1)[0]
        return label if count / len(self._frames) >= self.min_share else None

    def _track_candidate(self, now: float, candidate: Optional[int], dwell: float) -> None:
        if candidate != self._candidate:
            self._candidate = candidate
            self._candidate_since = now
        if candidate is not None and now - self._candidate_since >= dwell:
            self._stable = candidate


class JumpFilter:
    """Rejects frames where the head seems to turn faster than a real head can: a sign of a bad face fit.

    Frames are compared with the last accepted frame. After a real fast turn, the second frame that
    agrees with the first is accepted, so only one frame is lost.
    """

    def __init__(self, max_speed: float = 400.0):
        self.max_speed = max_speed  # degrees per second, yaw and pitch together
        self._ref = None
        self._pending = None

    def accept(self, now: float, features) -> bool:
        point = (now, float(features[0]), float(features[1]))
        if self._ref is None or self._slow(self._ref, point) or self._agrees_with_pending(point):
            self._ref, self._pending = point, None
            return True
        self._pending = point
        return False

    def _agrees_with_pending(self, point) -> bool:
        return self._pending is not None and self._slow(self._pending, point)

    def _slow(self, a, b) -> bool:
        dt = b[0] - a[0]
        return dt <= 0 or math.hypot(b[1] - a[1], b[2] - a[2]) / dt <= self.max_speed
