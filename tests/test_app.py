import threading

import pytest

from glancehop.app import SessionStopped, Tracker, _StoppableStream, status_from_engine, status_from_output

from .conftest import BENQ, LAPTOP
from .test_cli import make_runtime


def test_status_from_engine():
    assert status_from_engine("gaze: BenQ                     frame: BenQ") == "Looking at BenQ"
    assert status_from_engine("gaze: -                        frame: away") == "No screen"
    assert status_from_engine("gaze: paused (more than one face)") == "Paused (more than one face)"


def test_status_from_output():
    assert status_from_output("[1/3] Look at the laptop (Built-in). The cursor is in its centre.") == \
        "Calibrating: look at the laptop"
    assert status_from_output("Calibrating (10 s). Sit as usual.") == "Calibrating..."
    assert status_from_output("Running. Look at a screen") == "Tracking"
    assert status_from_output("      28 samples") is None


class Statuses:
    def __init__(self):
        self.seen, self.events = [], {}

    def __call__(self, text):
        self.seen.append(text)
        for prefix, event in self.events.items():
            if text.startswith(prefix):
                event.set()

    def reset(self):
        self.seen, self.events = [], {}

    def wait_for(self, prefix, timeout=10):
        event = self.events.setdefault(prefix, threading.Event())
        if any(s.startswith(prefix) for s in self.seen):
            return True
        return event.wait(timeout)


def tracker_for(screens, tmp_path, statuses):
    return Tracker(lambda: make_runtime(screens), tmp_path, statuses)


def test_tracker_runs_until_stopped(screens, tmp_path):
    statuses = Statuses()
    tracker = tracker_for(screens, tmp_path, statuses)
    tracker.start()
    assert statuses.wait_for("Looking at")
    assert tracker.running
    tracker.stop()
    assert not tracker.running and statuses.seen[-1] == "Stopped"
    assert "Calibrating: look at the laptop" in statuses.seen
    log = tracker.log_path.read_text()
    assert "Calibrating (30 s)" in log and "GlanceHop report: this session" in log
    assert "GlanceHop report: last session" in tracker.report().read_text()


def test_restart_with_full_and_debug(screens, tmp_path):
    statuses = Statuses()
    tracker = tracker_for(screens, tmp_path, statuses)
    tracker.start()
    assert statuses.wait_for("Looking at")
    statuses.reset()
    tracker.debug = True
    tracker.start(full=True)
    assert statuses.wait_for("Looking at")
    tracker.stop()
    assert tracker.log_path.read_text().count("Calibrating (30 s)") == 2
    assert list((tmp_path / "debug").glob("run-*.csv"))


def test_stop_during_calibration_ends_without_session(screens, tmp_path):
    statuses = Statuses()
    tracker = tracker_for(screens, tmp_path, statuses)
    stop_now = threading.Event()
    statuses.events["Calibrating"] = stop_now
    tracker.start()
    assert stop_now.wait(10)
    tracker._stop.set()
    tracker._thread.join(10)
    assert statuses.seen[-1] == "Stopped"
    assert not (tmp_path / "sessions.jsonl").exists()


def test_error_shows_in_status(tmp_path):
    statuses = Statuses()
    tracker = tracker_for([LAPTOP], tmp_path, statuses)
    tracker.start()
    tracker._thread.join(10)
    assert statuses.seen[-1] == "Error: GlanceHop needs at least two screens."


def test_crash_shows_log_path(screens, tmp_path):
    def broken():
        runtime = make_runtime(screens)
        runtime.open_features = lambda camera, home: (_ for _ in ()).throw(RuntimeError("boom"))
        return runtime

    statuses = Statuses()
    tracker = Tracker(broken, tmp_path, statuses)
    tracker.start()
    tracker._thread.join(10)
    assert statuses.seen[-1] == f"Error: see {tracker.log_path}"
    assert "RuntimeError: boom" in tracker.log_path.read_text()


def test_stoppable_stream_raises_after_stop():
    class Stream:
        entered = exited = False

        def read(self):
            return 1

        def __enter__(self):
            self.entered = True

        def __exit__(self, *exc):
            self.exited = True

    stop, inner = threading.Event(), Stream()
    with _StoppableStream(inner, stop) as stream:
        assert stream.read() == 1
        stop.set()
        with pytest.raises(SessionStopped):
            stream.read()
    assert inner.entered and inner.exited
