import numpy as np
import pytest

from glancehop.classifier import Calibration, ScreenProfile
from glancehop.history import append_history, combine_calibrations, load_history, matching

from .conftest import BENQ, DELL, LAPTOP


def cal(centroids, scale=(1.0, 1.0), stamp="t"):
    profiles = tuple(ScreenProfile(s.id, s.name, s.bounds, tuple(c), 30) for s, c in centroids.items())
    return Calibration(profiles, scale, stamp)


def test_history_roundtrip_and_matching(tmp_path, screens):
    path = tmp_path / "calibrations.jsonl"
    assert load_history(path) == []
    two = cal({LAPTOP: (0, 0), BENQ: (10, 0)})
    three = cal({LAPTOP: (0, 0), BENQ: (10, 0), DELL: (20, 0)})
    append_history(path, two, "full")
    append_history(path, three, "quick")
    path.write_text(path.read_text() + "\n")
    history = load_history(path)
    assert history == [two, three]
    assert matching(history, screens) == [three]
    assert matching(history, [LAPTOP, BENQ]) == [two]


def test_combine_takes_position_from_fresh_and_shape_from_history():
    earlier = [cal({LAPTOP: (0, -10), BENQ: (0, 10)}, scale=(2.0, 2.0))] * 3
    fresh = cal({LAPTOP: (5, -6), BENQ: (5, 14)}, scale=(4.0, 4.0))
    combined = combine_calibrations(fresh, earlier)
    centroids = [p.centroid for p in combined.profiles]
    assert centroids == [pytest.approx((5, -6)), pytest.approx((5, 14))]
    assert combined.scale == pytest.approx((2.5, 2.5))


def test_swapped_fresh_calibration_is_outvoted():
    earlier = [cal({LAPTOP: (0, -10), BENQ: (0, 10)})] * 9
    swapped = cal({LAPTOP: (0, 10), BENQ: (0, -10)})
    laptop, benq = (p.centroid for p in combine_calibrations(swapped, earlier).profiles)
    assert laptop[1] == pytest.approx(-8) and benq[1] == pytest.approx(8)


def test_combine_uses_only_last_ten():
    old = [cal({LAPTOP: (0, -50), BENQ: (0, 50)})] * 5
    recent = [cal({LAPTOP: (0, -10), BENQ: (0, 10)})] * 9
    fresh = cal({LAPTOP: (0, -10), BENQ: (0, 10)})
    laptop, _ = (p.centroid for p in combine_calibrations(fresh, old + recent).profiles)
    assert laptop[1] == pytest.approx(-10)
    assert combine_calibrations(fresh, old, size=1).profiles == fresh.profiles


def test_combine_handles_profile_order():
    earlier = [Calibration(tuple(reversed(cal({LAPTOP: (0, -10), BENQ: (0, 10)}).profiles)), (1.0, 1.0))]
    fresh = cal({LAPTOP: (0, -10), BENQ: (0, 10)})
    assert np.allclose([p.centroid for p in combine_calibrations(fresh, earlier).profiles], [(0, -10), (0, 10)])
