"""macOS backend: screens and cursor through Quartz (pyobjc)."""

import Quartz
from AppKit import NSScreen

from .geometry import Point, Screen


class MacCursor:
    def position(self) -> Point:
        loc = Quartz.CGEventGetLocation(Quartz.CGEventCreate(None))
        return (float(loc.x), float(loc.y))

    def warp(self, point: Point) -> None:
        Quartz.CGWarpMouseCursorPosition(point)
        # Without this, macOS ignores real mouse input for ~250 ms after a warp.
        Quartz.CGAssociateMouseAndMouseCursorPosition(True)

    def pressed(self) -> bool:
        return bool(Quartz.CGEventSourceButtonState(
            Quartz.kCGEventSourceStateCombinedSessionState, Quartz.kCGMouseButtonLeft
        ))


def _display_names() -> dict[int, str]:
    names = {}
    for screen in NSScreen.screens():
        display_id = int(screen.deviceDescription()["NSScreenNumber"])
        names[display_id] = str(screen.localizedName())
    return names


class MacScreens:
    def screens(self) -> list[Screen]:
        err, ids, count = Quartz.CGGetActiveDisplayList(16, None, None)
        if err:
            return []
        names = _display_names()
        result = []
        for display_id in ids[:count]:
            if Quartz.CGDisplayIsInMirrorSet(display_id) and not Quartz.CGDisplayIsMain(display_id):
                continue
            b = Quartz.CGDisplayBounds(display_id)
            name = names.get(int(display_id), f"Display {display_id}")
            result.append(Screen(int(display_id), name, b.origin.x, b.origin.y, b.size.width, b.size.height))
        return sorted(result, key=lambda s: (s.x, s.y))
