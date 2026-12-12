import json

import pytest

from glancehop.classifier import Calibration, ScreenProfile
from glancehop.geometry import Screen
from glancehop.history import append_history, load_history, matching, shift_to_posture

from .conftest import BENQ, DELL, LAPTOP


def cal(centroids, scale=(1.0, 1.0), stamp="t"):
    profiles = tuple(ScreenProfile(s.id, s.name, s.bounds, tuple(c), 30) for s, c in centroids.items())
    return Calibration(profiles, scale, stamp)


def test_history_roundtrip_and_matching(tmp_path, screens):
    path = tmp_path / "calibrations.jsonl"
    assert load_history(path) == []
    two = cal({LAPTOP: (0, 0), BENQ: (10, 0)})
    three = cal({LAPTOP: (0, 0), BENQ: (10, 0), DELL: (20, 0)})
    append_history(path, two)
    append_history(path, three)
    path.write_text(path.read_text() + "\n")
    history = load_history(path)
    assert history == [two, three]
    assert matching(history, screens) == [three]
    assert matching(history, [LAPTOP, BENQ]) == [two]


def test_short_calibrations_in_old_files_are_ignored(tmp_path):
    path = tmp_path / "calibrations.jsonl"
    full = cal({LAPTOP: (0, 0), BENQ: (10, 0)})
    append_history(path, full)
    quick = json.loads(path.read_text()) | {"kind": "quick"}
    path.write_text(path.read_text() + json.dumps(quick) + "\n")
    assert load_history(path) == [full]


def test_moved_screen_does_not_match():
    moved = Screen(BENQ.id, BENQ.name, BENQ.x + 500, BENQ.y, BENQ.width, BENQ.height)
    assert matching([cal({LAPTOP: (0, 0), BENQ: (10, 0)})], [LAPTOP, moved]) == []


def test_check_shifts_saved_calibration_by_mean_offset():
    saved = cal({LAPTOP: (0, -10), BENQ: (0, 10)}, scale=(2.0, 2.0), stamp="old")
    check = cal({LAPTOP: (4, -13.5), BENQ: (5, 6.5)}, scale=(0.5, 0.5), stamp="new")
    result = shift_to_posture(saved, check)
    assert result.offset == pytest.approx((4.5, -3.5))
    assert [p.centroid for p in result.calibration.profiles] == [pytest.approx((4.5, -13.5)), pytest.approx((4.5, 6.5))]
    assert result.calibration.scale == (2.0, 2.0) and result.calibration.created_at == "new"
    assert result.worst == pytest.approx(0.25) and result.limit == pytest.approx(5.0)


def test_check_that_does_not_fit_is_rejected():
    saved = cal({LAPTOP: (0, -10), BENQ: (0, 10)})
    swapped = cal({LAPTOP: (0, 10), BENQ: (0, -10)})
    result = shift_to_posture(saved, swapped)
    assert result.calibration is None and result.worst > result.limit


def test_real_bad_five_second_check_is_rejected():
    """Numbers from a real full calibration and a real 5 s calibration on the same three screens."""
    full = Calibration(tuple(ScreenProfile(s.id, s.name, s.bounds, c, 200) for s, c in [
        (LAPTOP, (0.04, -5.49, 0.49, 0.44)), (BENQ, (-6.73, -20.62, 0.46, 0.47)), (DELL, (-36.33, -18.62, 0.25, 0.52))]),
        (8.21, 1.98, 0.07, 0.04))
    quick = Calibration(tuple(ScreenProfile(s.id, s.name, s.bounds, c, 28) for s, c in [
        (LAPTOP, (0.52, -10.2, 0.5, 0.46)), (BENQ, (-5.61, -12.47, 0.51, 0.49)), (DELL, (-8.73, -22.91, 0.52, 0.5))]),
        (2.31, 1.85, 0.02, 0.03))
    assert shift_to_posture(full, quick).calibration is None
