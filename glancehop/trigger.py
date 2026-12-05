import threading
from typing import Callable, Optional, Protocol, Sequence

from .geometry import Point, Screen, screen_at


class Cursor(Protocol):
    def position(self) -> Point: ...

    def warp(self, point: Point) -> None: ...

    def pressed(self) -> bool: ...


WarpListener = Callable[[Screen, Point], None]


class WarpController:
    """Warps the cursor to the centre of a screen once, when the gaze moves to it.

    While the gaze stays on one screen the cursor is left alone. Called from the camera loop
    and the hotkey thread, so state is behind a lock.
    """

    def __init__(self, screens: Sequence[Screen], cursor: Cursor, on_warp: Optional[WarpListener] = None):
        self._screens = list(screens)
        self._by_id = {s.id: s for s in screens}
        self._cursor = cursor
        self._on_warp = on_warp
        self._lock = threading.Lock()
        self._gaze: Optional[int] = None
        self._handled: Optional[int] = None

    @property
    def gaze(self) -> Optional[int]:
        with self._lock:
            return self._gaze

    def set_gaze(self, screen_id: Optional[int]) -> Optional[Point]:
        with self._lock:
            self._gaze = screen_id
            if screen_id is None or screen_id == self._handled:
                return None
            # A held button means a drag; retry on a later frame once it is released.
            if self._cursor.pressed():
                return None
            self._handled = screen_id
            return self._warp_to_gaze()

    def on_hotkey(self) -> Optional[Point]:
        with self._lock:
            return self._warp_to_gaze()

    def _warp_to_gaze(self) -> Optional[Point]:
        target = self._by_id.get(self._gaze) if self._gaze is not None else None
        current = screen_at(self._screens, self._cursor.position())
        if target is None or current is None or current.id == target.id:
            return None
        self._cursor.warp(target.centre)
        if self._on_warp:
            self._on_warp(target, target.centre)
        return target.centre
