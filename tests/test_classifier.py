import json
import numpy as np
import pytest

from glancehop.classifier import (
    NearestCentroid,
    accuracy_by_screen,
    fit,
    load_calibration,
    save_calibration,
    separations,
)
from glancehop.errors import CalibrationError

from .conftest import BENQ, DELL, LAPTOP

CENTRES = {LAPTOP: [-10, 15, 0.5, 0.7], BENQ: [10, 0, 0.5, 0.5], DELL: [40, 0, 0.6, 0.5]}


def make_samples(noise=0.5, n=30, seed=1):
    rng = np.random.default_rng(seed)
    scale = np.array([1, 1, 0.01, 0.01]) * noise
    return {s: [np.array(c) + rng.normal(0, 1, 4) * scale for _ in range(n)] for s, c in CENTRES.items()}


def test_fit_and_classify():
    samples = make_samples()
    clf = NearestCentroid(fit(samples))
    assert clf.classify([39, 1, 0.6, 0.5]).screen_id == DELL.id
    assert clf.classify([-9, 14, 0.5, 0.7]).screen_id == LAPTOP.id
    assert all(v == 1.0 for v in accuracy_by_screen(fit(samples), samples).values())


def test_far_from_every_screen_is_none():
    clf = NearestCentroid(fit(make_samples()))
    assert clf.classify([10, -60, 0.5, 0.5]) is None
    assert NearestCentroid(fit(make_samples()), max_distance=None).classify([10, -60, 0.5, 0.5]) is not None


def test_fit_needs_two_screens():
    with pytest.raises(CalibrationError):
        fit({LAPTOP: [np.zeros(4)]})


def test_fit_rejects_empty_screen():
    with pytest.raises(CalibrationError, match="BenQ"):
        fit({LAPTOP: [np.zeros(4)], BENQ: []})


def test_zero_spread_uses_min_scale():
    cal = fit({LAPTOP: [np.zeros(4)] * 3, BENQ: [np.ones(4)] * 3})
    assert all(s > 0 for s in cal.scale)


def test_save_load_roundtrip(tmp_path):
    cal = fit(make_samples())
    path = save_calibration(cal, tmp_path / "sub" / "calibration.json")
    assert load_calibration(path) == cal


def test_load_missing(tmp_path):
    with pytest.raises(CalibrationError, match="calibrate"):
        load_calibration(tmp_path / "none.json")


def test_load_other_version(tmp_path):
    path = save_calibration(fit(make_samples()), tmp_path / "c.json")
    data = json.loads(path.read_text())
    data["version"] = 99
    path.write_text(json.dumps(data))
    with pytest.raises(CalibrationError, match="version"):
        load_calibration(path)


def test_prefer_current_screen_within_margin():
    clf = NearestCentroid(fit(make_samples()), margin=100)
    assert clf.classify([39, 0, 0.6, 0.5], prefer=BENQ.id).screen_id == BENQ.id
    assert NearestCentroid(fit(make_samples())).classify([39, 0, 0.6, 0.5], prefer=BENQ.id).screen_id == DELL.id
    assert clf.classify([39, 0, 0.6, 0.5], prefer=999).screen_id == DELL.id


def test_separations():
    pairs = separations(fit(make_samples()))
    assert [(a, b) for a, b, _ in pairs] == [("Built-in", "BenQ"), ("Built-in", "Dell"), ("BenQ", "Dell")]
    assert all(d > 4 for _, _, d in pairs)


def test_use_subset_of_features():
    clf = NearestCentroid(fit(make_samples()), max_distance=None)
    dell_bad_yaw = [10, 0, 0.6, 0.5]
    assert clf.classify(dell_bad_yaw).screen_id == BENQ.id
    assert clf.classify(dell_bad_yaw, use=("pitch", "iris_x", "iris_y")).screen_id == DELL.id
    assert set(clf.distances(dell_bad_yaw, use=("iris_x",))) == {LAPTOP.id, BENQ.id, DELL.id}
