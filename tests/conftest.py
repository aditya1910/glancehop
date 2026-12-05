import pytest

from glancehop.geometry import Screen

LAPTOP = Screen(1, "Built-in", 0, 0, 1512, 982)
BENQ = Screen(2, "BenQ", 1512, -458, 2560, 1440)
DELL = Screen(3, "Dell", 4072, -458, 1080, 1920)


class FakeClock:
    def __init__(self, start: float = 100.0):
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds

    def sleep(self, seconds: float) -> None:
        self.now += seconds


class FakeCursor:
    def __init__(self, point=(100.0, 100.0)):
        self.point = point
        self.warps = []
        self.button_down = False

    def position(self):
        return self.point

    def pressed(self):
        return self.button_down

    def warp(self, point):
        self.warps.append(point)
        self.point = point


@pytest.fixture
def screens():
    return [LAPTOP, BENQ, DELL]


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture
def cursor():
    return FakeCursor()
