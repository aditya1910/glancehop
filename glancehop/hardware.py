"""Camera, face tracker and input listeners. Needs real hardware, so tests use fakes instead."""

import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from .errors import GlanceHopError
from .features import MULTIPLE_FACES, HandOnFace, extract_features, hand_on_face
from .metrics import SessionMetrics
from .model import ensure_model
from .trigger import WarpController


class FeatureStream:
    """Webcam frames -> MediaPipe face and hand models -> features, HandOnFace, None (no face) or MULTIPLE_FACES."""

    def __init__(self, camera_index: int, home: Path):
        import cv2
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self._cv2 = cv2
        self._mp = mp
        self._cap = cv2.VideoCapture(camera_index, cv2.CAP_AVFOUNDATION)
        if not self._cap.isOpened():
            raise GlanceHopError(
                f"Cannot open camera {camera_index}. Give Camera access to GlanceHop or to your terminal app "
                "(System Settings > Privacy & Security > Camera), then try again."
            )
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(ensure_model(home, "face"))),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=2,
            output_facial_transformation_matrixes=True,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(ensure_model(home, "hand"))),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
        ))
        self._t0 = time.monotonic()
        self._last_ts = -1

    def read(self):
        ok, frame = self._cap.read()
        if not ok:
            return None
        rgb = self._cv2.cvtColor(frame, self._cv2.COLOR_BGR2RGB)
        # VIDEO mode rejects timestamps that do not strictly increase.
        ts = max(int((time.monotonic() - self._t0) * 1000), self._last_ts + 1)
        self._last_ts = ts
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(image, ts)
        if len(result.face_landmarks) > 1:
            return MULTIPLE_FACES
        if not result.face_landmarks or not result.facial_transformation_matrixes:
            return None
        points = np.array([(p.x, p.y, p.z) for p in result.face_landmarks[0]])
        hands = [np.array([(p.x, p.y) for p in hand]) for hand in self._hands.detect_for_video(image, ts).hand_landmarks]
        features = extract_features(points, result.facial_transformation_matrixes[0])
        return HandOnFace(features) if hand_on_face(points, hands) else features

    def close(self) -> None:
        self._landmarker.close()
        self._hands.close()
        self._cap.release()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def start_input(controller: WarpController, metrics: SessionMetrics, hotkey: str,
                out: Callable[[str], None]) -> Callable[[], None]:
    """Start the hotkey listener and the passive mouse watcher. Returns a function that stops both."""
    from pynput import keyboard, mouse

    hotkeys = keyboard.GlobalHotKeys({hotkey: controller.on_hotkey})
    watcher = mouse.Listener(
        on_move=lambda x, y: metrics.on_move((float(x), float(y))),
        on_click=lambda x, y, button, pressed: metrics.on_click((float(x), float(y)), pressed),
    )
    for listener in (hotkeys, watcher):
        listener.start()
        listener.wait()
    if not getattr(hotkeys, "IS_TRUSTED", True):
        out("Warning: no Input Monitoring access, so the hotkey will not work. See README > Permissions.")
    if not getattr(watcher, "IS_TRUSTED", True):
        out("Warning: no Accessibility access, so the error report will be empty. See README > Permissions.")

    def stop() -> None:
        watcher.stop()
        hotkeys.stop()

    return stop


class Speaker:
    """macOS `say`. Each phrase waits for the previous one, so phrases do not overlap."""

    def __init__(self):
        self._current: Optional[subprocess.Popen] = None

    def __call__(self, text: str) -> None:
        if self._current is not None:
            self._current.wait()
        self._current = subprocess.Popen(["say", text], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def default_runtime():
    from .cli import Runtime

    if sys.platform != "darwin":
        raise GlanceHopError("Only macOS is supported in this prototype.")
    from .mac import MacCursor, MacScreens

    return Runtime(
        cursor=MacCursor(),
        screens=MacScreens(),
        open_features=FeatureStream,
        start_input=start_input,
        clock=time.monotonic,
        sleep=time.sleep,
        announce=Speaker(),
    )
