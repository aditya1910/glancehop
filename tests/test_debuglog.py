from datetime import datetime

from glancehop.debuglog import DebugLog, NullDebugLog, debug_log_path

from .conftest import BENQ, LAPTOP


def test_path_has_timestamp(tmp_path):
    assert debug_log_path(tmp_path, datetime(2026, 12, 5, 9, 30, 1)) == tmp_path / "debug" / "run-20261205-093001.csv"


def test_frames_and_events(tmp_path, clock):
    log = DebugLog(tmp_path / "d" / "x.csv", [LAPTOP, BENQ], clock)
    clock.advance(0.5)
    log.frame(clock(), 1, [10.0, -5.0, 0.5, 0.45], {1: 3.21, 2: 0.5}, raw=2, stable=1)
    log.frame(clock(), 0)
    log.frame(clock(), 1, note="hand on face")
    log.event("warp:BenQ")
    for _ in range(40):
        log.frame(clock(), 2)
    log.close()
    lines = (tmp_path / "d" / "x.csv").read_text().splitlines()
    assert lines[1] == "0.500,1,10.0000,-5.0000,0.5000,0.4500,3.21,0.50,BenQ,Built-in,"
    assert lines[2] == "0.500,0,,,,,,,,,"
    assert lines[3] == "0.500,1,,,,,,,,,hand on face"
    assert lines[4] == "0.500,,,,,,,,,,warp:BenQ"
    assert len(lines) == 45


def test_null_log_does_nothing():
    log = NullDebugLog()
    log.frame(1.0, 1)
    log.event("x")
    log.close()
    assert log.path is None
