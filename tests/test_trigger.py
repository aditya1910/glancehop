import pytest

from glancehop.trigger import WarpController

from .conftest import BENQ, DELL, LAPTOP


@pytest.fixture
def ctl(screens, cursor):
    warps = []
    controller = WarpController(screens, cursor, on_warp=lambda s, p: warps.append((s.id, p)))
    controller.warps = warps
    return controller


def test_gaze_change_warps_to_centre_once(ctl, cursor):
    assert ctl.set_gaze(DELL.id) == DELL.centre
    assert ctl.warps == [(DELL.id, DELL.centre)]
    cursor.point = (4200, 0)
    assert ctl.set_gaze(DELL.id) is None
    assert cursor.warps == [DELL.centre]


def test_cursor_free_while_gaze_stays(ctl, cursor):
    ctl.set_gaze(BENQ.id)
    cursor.point = (100, 100)
    assert ctl.set_gaze(BENQ.id) is None


def test_no_warp_when_cursor_already_on_gaze_screen(ctl, cursor):
    assert ctl.set_gaze(LAPTOP.id) is None
    assert cursor.warps == []


def test_switch_back_warps_again(ctl, cursor):
    ctl.set_gaze(DELL.id)
    assert ctl.set_gaze(LAPTOP.id) == LAPTOP.centre


def test_away_then_same_screen_does_not_warp(ctl, cursor):
    ctl.set_gaze(DELL.id)
    cursor.point = (100, 100)
    assert ctl.set_gaze(None) is None
    assert ctl.set_gaze(DELL.id) is None


def test_drag_defers_warp_until_release(ctl, cursor):
    cursor.button_down = True
    assert ctl.set_gaze(DELL.id) is None
    cursor.button_down = False
    assert ctl.set_gaze(DELL.id) == DELL.centre


def test_hotkey_warps_to_gaze_screen(ctl, cursor):
    assert ctl.on_hotkey() is None
    ctl.set_gaze(BENQ.id)
    cursor.point = (100, 100)
    assert ctl.on_hotkey() == BENQ.centre
    assert ctl.on_hotkey() is None


def test_unknown_gaze_screen_ignored(ctl, cursor):
    assert ctl.set_gaze(42) is None
    assert cursor.warps == []
