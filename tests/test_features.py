import math

import numpy as np
import pytest

from glancehop.features import EYES, bounding_box, extract_features, hand_on_face, head_angles, iris_offsets


def rotation_y(deg):
    r = math.radians(deg)
    m = np.eye(4)
    m[0, 0], m[0, 2], m[2, 0], m[2, 2] = math.cos(r), math.sin(r), -math.sin(r), math.cos(r)
    return m


def rotation_x(deg):
    r = math.radians(deg)
    m = np.eye(4)
    m[1, 1], m[1, 2], m[2, 1], m[2, 2] = math.cos(r), -math.sin(r), math.sin(r), math.cos(r)
    return m


def face(iris_x=0.5, iris_y=0.5):
    pts = np.zeros((478, 3))
    for i, (iris, corner_a, corner_b, upper, lower) in enumerate(EYES):
        left = 0.3 + i * 0.3
        pts[corner_a] = (left, 0.5, 0)
        pts[corner_b] = (left + 0.1, 0.5, 0)
        pts[upper] = (left + 0.05, 0.48, 0)
        pts[lower] = (left + 0.05, 0.52, 0)
        pts[iris] = (left + 0.1 * iris_x, 0.48 + 0.04 * iris_y, 0)
    return pts


def test_head_angles_identity():
    assert head_angles(np.eye(4)) == pytest.approx((0.0, 0.0))


def test_head_angles_yaw_and_pitch():
    assert head_angles(rotation_y(30))[0] == pytest.approx(30)
    assert head_angles(rotation_x(15))[1] == pytest.approx(15)


def test_iris_offsets():
    assert iris_offsets(face(0.2, 0.8)) == pytest.approx((0.2, 0.8))


def test_iris_offsets_closed_eye_is_centre():
    pts = face()
    for _, _, _, upper, lower in EYES:
        pts[lower] = pts[upper]
    assert iris_offsets(pts)[1] == pytest.approx(0.5)


def test_extract_features_order():
    feats = extract_features(face(0.7, 0.4), rotation_y(20))
    assert feats == pytest.approx([20, 0, 0.7, 0.4])


FACE_BOX = np.array([[0.4, 0.3], [0.6, 0.3], [0.4, 0.6], [0.6, 0.6]])


def test_bounding_box():
    assert bounding_box(FACE_BOX) == pytest.approx((0.4, 0.3, 0.6, 0.6))


def test_hand_over_mouth_is_detected():
    hand = np.array([[0.45, 0.5], [0.55, 0.7]])
    assert hand_on_face(FACE_BOX, [hand])


def test_hand_away_or_barely_touching_is_ignored():
    away = np.array([[0.7, 0.7], [0.9, 0.9]])
    edge = np.array([[0.59, 0.59], [0.7, 0.7]])
    assert not hand_on_face(FACE_BOX, [away, edge])
    assert not hand_on_face(FACE_BOX, [])


def test_degenerate_face_box():
    assert not hand_on_face(np.array([[0.5, 0.5], [0.5, 0.5]]), [np.array([[0.4, 0.4], [0.6, 0.6]])])
