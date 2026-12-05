import math
from dataclasses import dataclass
from typing import Optional, Sequence

Point = tuple[float, float]
Bounds = tuple[float, float, float, float]


@dataclass(frozen=True)
class Screen:
    """A display in global desktop points. Origin is the top-left of the main display, y grows down."""

    id: int
    name: str
    x: float
    y: float
    width: float
    height: float

    @property
    def bounds(self) -> Bounds:
        return (self.x, self.y, self.width, self.height)

    @property
    def centre(self) -> Point:
        return (self.x + self.width / 2, self.y + self.height / 2)

    def contains(self, point: Point) -> bool:
        px, py = point
        return self.x <= px < self.x + self.width and self.y <= py < self.y + self.height

    def distance_to(self, point: Point) -> float:
        px, py = point
        dx = max(self.x - px, 0.0, px - (self.x + self.width))
        dy = max(self.y - py, 0.0, py - (self.y + self.height))
        return math.hypot(dx, dy)


def screen_at(screens: Sequence[Screen], point: Point) -> Optional[Screen]:
    """The screen that holds the point, else the nearest one (macOS can report a point on an outer edge)."""
    if not screens:
        return None
    for screen in screens:
        if screen.contains(point):
            return screen
    return min(screens, key=lambda s: s.distance_to(point))
