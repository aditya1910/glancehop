"""Error-rate tracking from the user's own mouse actions, and the report built from it."""

import json
import threading
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional, Sequence

from .geometry import Point, Screen, screen_at

CORRECTION_WINDOW = 3.0
CONFIRM_WINDOW = 5.0
WARP_GRACE = 0.2
COUNT_KEYS = (
    "jumps", "wrong_jumps", "confirmed_jumps", "missed_jumps",
    "clicks", "clicks_agree", "clicks_disagree", "clicks_no_gaze", "moves",
)


@dataclass
class _Warp:
    time: float
    target_id: int
    judged: bool = False


class SessionMetrics:
    """Counts jumps, wrong jumps, missed jumps, and whether the gaze matched the screen at each click.

    - Wrong jump: after a jump to B, the user moves the cursor out of B within 3 s.
    - Confirmed jump: after a jump to B, the user clicks on B within 5 s.
    - Missed jump: the user moves the cursor to another screen with no jump before it.
    - Click agreement: at a click the user looks at the cursor, so the gaze should be the clicked screen.
    """

    def __init__(self, screens: Sequence[Screen], clock: Callable[[], float],
                 gaze: Callable[[], Optional[int]], pressed: Callable[[], bool]):
        self._screens = list(screens)
        self._names = {s.id: s.name for s in screens}
        self._clock = clock
        self._gaze = gaze
        self._pressed = pressed
        self._lock = threading.Lock()
        self._start = clock()
        self._counts: Counter = Counter()
        self._per_screen = {s.id: Counter() for s in screens}
        self._cursor_screen: Optional[int] = None
        self._warp: Optional[_Warp] = None
        self._suspended = False

    @contextmanager
    def suspended(self):
        """Ignore mouse events, for example while recalibration moves the cursor."""
        with self._lock:
            self._suspended = True
        try:
            yield
        finally:
            with self._lock:
                self._suspended = False
                self._cursor_screen = None

    def record_warp(self, screen: Screen, point: Point) -> None:
        with self._lock:
            self._counts["jumps"] += 1
            self._warp = _Warp(self._clock(), screen.id)
            self._cursor_screen = screen.id

    def on_move(self, point: Point) -> None:
        with self._lock:
            if self._suspended:
                return
            now = self._clock()
            self._counts["moves"] += 1
            screen = screen_at(self._screens, point)
            previous, self._cursor_screen = self._cursor_screen, screen.id
            if previous is None or previous == screen.id or self._pressed():
                return
            # Move events queued before a warp still report the old screen.
            if self._warp and now - self._warp.time < WARP_GRACE:
                return
            self._judge_crossing(now, previous)

    def on_click(self, point: Point, pressed: bool) -> None:
        if not pressed:
            return
        with self._lock:
            if self._suspended:
                return
            screen = screen_at(self._screens, point)
            gaze = self._gaze()
            key = "clicks_no_gaze" if gaze is None else "clicks_agree" if gaze == screen.id else "clicks_disagree"
            self._counts["clicks"] += 1
            self._counts[key] += 1
            self._per_screen[screen.id]["clicks"] += 1
            self._per_screen[screen.id]["agree"] += key == "clicks_agree"
            self._confirm(self._clock(), screen.id)

    def _judge_crossing(self, now: float, previous: int) -> None:
        warp = self._warp
        if warp and not warp.judged and previous == warp.target_id and now - warp.time <= CORRECTION_WINDOW:
            warp.judged = True
            self._counts["wrong_jumps"] += 1
        else:
            self._counts["missed_jumps"] += 1

    def _confirm(self, now: float, screen_id: int) -> None:
        warp = self._warp
        if warp and not warp.judged and warp.target_id == screen_id and now - warp.time <= CONFIRM_WINDOW:
            warp.judged = True
            self._counts["confirmed_jumps"] += 1

    def summary(self) -> dict:
        with self._lock:
            return {
                "ended_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "seconds": round(self._clock() - self._start, 1),
                **{key: self._counts[key] for key in COUNT_KEYS},
                "screens": {self._names[sid]: {"clicks": c["clicks"], "agree": c["agree"]}
                            for sid, c in self._per_screen.items()},
            }


def append_session(path: Path, summary: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as fh:
        fh.write(json.dumps(summary) + "\n")


def load_sessions(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def combine(sessions: Sequence[dict]) -> dict:
    total = {"seconds": sum(s["seconds"] for s in sessions)}
    for key in COUNT_KEYS:
        total[key] = sum(s.get(key, 0) for s in sessions)
    screens: dict[str, Counter] = {}
    for session in sessions:
        for name, counts in session.get("screens", {}).items():
            screens.setdefault(name, Counter()).update(counts)
    total["screens"] = {name: dict(c) for name, c in screens.items()}
    return total


def _pct(part: int, whole: int) -> str:
    return f"{part / whole:.0%}" if whole else "-"


def _duration(seconds: float) -> str:
    minutes = int(seconds // 60)
    return f"{minutes // 60} h {minutes % 60} min" if minutes >= 60 else f"{minutes} min"


def format_report(summary: dict, title: str) -> str:
    s = summary
    lines = [
        f"GlanceHop report: {title} ({_duration(s['seconds'])})",
        f"  Wrong-jump rate:   {_pct(s['wrong_jumps'], s['jumps'])}"
        f"  ({s['wrong_jumps']} of {s['jumps']} jumps; {s['confirmed_jumps']} confirmed by a click)",
        f"  Missed jumps:      {s['missed_jumps']}  (you moved the cursor to another screen yourself)",
        f"  Gaze at clicks:    {_pct(s['clicks_agree'], s['clicks'])} on the clicked screen"
        f"  ({s['clicks']} clicks: {s['clicks_disagree']} other screen, {s['clicks_no_gaze']} no gaze)",
    ]
    for name, counts in s["screens"].items():
        lines.append(f"    {name}: {counts.get('clicks', 0)} clicks, "
                     f"{_pct(counts.get('agree', 0), counts.get('clicks', 0))} gaze on it")
    if s["moves"] == 0 and s["seconds"] > 0:
        lines.append("  No mouse events arrived: give your terminal Accessibility access (README > Permissions).")
    return "\n".join(lines)
