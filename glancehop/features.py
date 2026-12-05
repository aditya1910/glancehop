import math
from dataclasses import dataclass

import numpy as np

FEATURE_NAMES = ("yaw", "pitch", "iris_x", "iris_y")


@dataclass(frozen=True)
class PausedFrame:
    """Returned instead of features when the frame must not steer the cursor."""

    reason: str
    faces: int


MULTIPLE_FACES = PausedFrame("more than one face", 2)


@dataclass(frozen=True)
class HandOnFace:
    """Features from a frame where a hand covers part of the face. The head turn (yaw) is unreliable then."""

    features: np.ndarray


# Values a hand on the face does not disturb much: the eyes stay visible, and pitch keeps its mean.
HAND_SAFE_FEATURES = ("pitch", "iris_x", "iris_y")

# MediaPipe Face Landmarker (478 points): iris centre, two eye corners, upper lid, lower lid.
EYES = (
    (468, 33, 133, 159, 145),
    (473, 362, 263, 386, 374),
)


def head_angles(matrix) -> tuple[float, float]:
    """Yaw and pitch in degrees from MediaPipe's 4x4 facial transformation matrix."""
    rot = np.asarray(matrix, dtype=float)[:3, :3]
    yaw = math.degrees(math.atan2(rot[0, 2], rot[2, 2]))
    pitch = math.degrees(math.asin(float(np.clip(-rot[1, 2], -1.0, 1.0))))
    return yaw, pitch


def _ratio(value: float, a: float, b: float) -> float:
    lo, hi = min(a, b), max(a, b)
    span = hi - lo
    if span < 1e-6:
        return 0.5
    return (value - lo) / span


def iris_offsets(landmarks) -> tuple[float, float]:
    """Iris position inside each eye opening (0..1), averaged over both eyes."""
    pts = np.asarray(landmarks, dtype=float)
    xs, ys = [], []
    for iris, corner_a, corner_b, upper, lower in EYES:
        xs.append(_ratio(pts[iris, 0], pts[corner_a, 0], pts[corner_b, 0]))
        ys.append(_ratio(pts[iris, 1], pts[upper, 1], pts[lower, 1]))
    return float(np.mean(xs)), float(np.mean(ys))


def extract_features(landmarks, matrix) -> np.ndarray:
    yaw, pitch = head_angles(matrix)
    iris_x, iris_y = iris_offsets(landmarks)
    return np.array([yaw, pitch, iris_x, iris_y], dtype=float)


def bounding_box(points) -> tuple[float, float, float, float]:
    pts = np.asarray(points, dtype=float)[:, :2]
    (x0, y0), (x1, y1) = pts.min(axis=0), pts.max(axis=0)
    return float(x0), float(y0), float(x1), float(y1)


def _overlap_share(face, hand) -> float:
    width = min(face[2], hand[2]) - max(face[0], hand[0])
    height = min(face[3], hand[3]) - max(face[1], hand[1])
    face_area = (face[2] - face[0]) * (face[3] - face[1])
    if width <= 0 or height <= 0 or face_area <= 0:
        return 0.0
    return width * height / face_area


def hand_on_face(face_points, hands, min_share: float = 0.02) -> bool:
    """True when any hand covers at least `min_share` of the face box (the face fit is then unreliable)."""
    face = bounding_box(face_points)
    return any(_overlap_share(face, bounding_box(hand)) >= min_share for hand in hands)
