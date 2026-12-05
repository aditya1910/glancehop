from glancehop.geometry import screen_at

from .conftest import BENQ, DELL, LAPTOP


def test_centre_and_bounds():
    assert BENQ.centre == (1512 + 1280, -458 + 720)
    assert DELL.bounds == (4072, -458, 1080, 1920)


def test_screen_at_inside(screens):
    assert screen_at(screens, (10, 10)) == LAPTOP
    assert screen_at(screens, (2000, -400)) == BENQ
    assert screen_at(screens, (4100, 1400)) == DELL


def test_right_edge_belongs_to_next_screen(screens):
    assert screen_at(screens, (1512, 10)) == BENQ


def test_screen_at_outside_returns_nearest(screens):
    assert screen_at(screens, (5200, 0)) == DELL
    assert screen_at(screens, (100, 1500)) == LAPTOP


def test_screen_at_no_screens():
    assert screen_at([], (0, 0)) is None
