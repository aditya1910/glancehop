import numpy as np
import pytest

from glancehop.calibrate import calibrate_screens, collect, spoken_names
from glancehop.classifier import NearestCentroid
from glancehop.errors import CalibrationError
from glancehop.features import MULTIPLE_FACES, HandOnFace
from glancehop.geometry import Screen, screen_at

from .conftest import BENQ, DELL, LAPTOP

CENTRES = {LAPTOP.id: [-10, 15, 0.5, 0.7], BENQ.id: [10, 0, 0.5, 0.5], DELL.id: [40, 0, 0.6, 0.5]}


def gaze_reader(screens, cursor, clock, rng, overlap=False):
    """Fake camera: the user looks where the calibration put the cursor."""

    def read():
        clock.advance(1 / 15)
        sid = screen_at(screens, cursor.point).id
        centre = CENTRES[BENQ.id] if overlap else CENTRES[sid]
        return np.array(centre) + rng.normal(0, 0.3, 4) * [1, 1, 0.01, 0.01]

    return read


def test_collect_skips_missing_faces(clock):
    frames = iter([None, np.ones(4), MULTIPLE_FACES, np.ones(4), HandOnFace(np.ones(4))] * 10)

    def read():
        clock.advance(0.1)
        return next(frames)

    assert len(collect(read, clock, 1.0)) == 4


def test_calibrate_all_screens(screens, cursor, clock):
    lines, spoken = [], []
    read = gaze_reader(screens, cursor, clock, np.random.default_rng(0))
    start = clock()
    cal = calibrate_screens(screens, read, cursor, clock, lines.append, announce=spoken.append)
    assert clock() - start == pytest.approx(30, abs=0.5)
    assert spoken == ["Look at the laptop", "Look at the left monitor", "Look at the right monitor", "Calibration done"]
    assert cursor.warps == [s.centre for s in screens]
    assert [p.screen_id for p in cal.profiles] == [1, 2, 3]
    assert NearestCentroid(cal).classify(CENTRES[DELL.id]).screen_id == DELL.id
    assert not any("Warning" in line for line in lines)


def test_calibrate_warns_on_similar_screens(screens, cursor, clock):
    lines = []
    read = gaze_reader(screens, cursor, clock, np.random.default_rng(0), overlap=True)
    calibrate_screens(screens, read, cursor, clock, lines.append)
    assert any("Warning" in line for line in lines)
    lines.clear()
    calibrate_screens(screens, read, cursor, clock, lines.append, report=False)
    assert not any("Warning" in line or "apart" in line for line in lines)


def test_calibrate_fails_without_face(screens, cursor, clock):
    def read():
        clock.advance(1 / 15)

    with pytest.raises(CalibrationError, match="Camera access"):
        calibrate_screens(screens, read, cursor, clock, lambda _: None)


def test_short_calibration_scales_settle(screens, cursor, clock):
    read = gaze_reader(screens, cursor, clock, np.random.default_rng(0))
    start = clock()
    calibrate_screens(screens, read, cursor, clock, lambda _: None, total_seconds=5)
    assert clock() - start == pytest.approx(5, abs=0.5)


def test_spoken_names_two_monitors_side_by_side(screens):
    assert spoken_names(screens) == {1: "the laptop", 2: "the left monitor", 3: "the right monitor"}


def test_spoken_names_same_model_uses_position():
    a, b = Screen(7, "DELL S2421HN", 0, 0, 1920, 1080), Screen(8, "DELL S2421HN", 1920, 0, 1920, 1080)
    assert spoken_names([b, a]) == {7: "the left monitor", 8: "the right monitor"}


def test_spoken_names_single_monitor():
    assert spoken_names([LAPTOP, BENQ]) == {1: "the laptop", 2: "the monitor"}


def test_spoken_names_stacked_monitors():
    top, bottom = Screen(5, "A", 0, -1080, 1920, 1080), Screen(6, "B", 100, 0, 1920, 1080)
    assert spoken_names([bottom, top]) == {5: "the top monitor", 6: "the bottom monitor"}


def test_spoken_names_three_and_four_monitors():
    mons = [Screen(i, "M", i * 2000, 0, 1920, 1080) for i in range(4)]
    assert list(spoken_names(mons[:3]).values()) == ["the left monitor", "the middle monitor", "the right monitor"]
    assert spoken_names(mons)[3] == "monitor 4 from the left"
