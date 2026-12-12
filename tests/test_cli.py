import numpy as np
import pytest

from glancehop import cli
from glancehop.errors import GlanceHopError
from glancehop.geometry import screen_at

from .conftest import BENQ, DELL, LAPTOP, FakeClock, FakeCursor

CENTRES = {LAPTOP.id: [-10, 15, 0.5, 0.7], BENQ.id: [10, 0, 0.5, 0.5], DELL.id: [40, 0, 0.6, 0.5]}


class FakeScreens:
    def __init__(self, screens):
        self._screens = screens

    def screens(self):
        return list(self._screens)


class FakeStream:
    """Looks at whichever screen the cursor is on, like a user following calibration."""

    def __init__(self, runtime, screens):
        self.runtime, self.screens = runtime, screens
        self.rng = np.random.default_rng(0)
        self.closed = False
        self.blank = False

    def read(self):
        if self.blank:
            return None
        sid = screen_at(self.screens, self.runtime.cursor.point).id
        return np.array(CENTRES[sid]) + self.rng.normal(0, 0.3, 4) * [1, 1, 0.01, 0.01]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.closed = True


def make_runtime(screens):
    clock = FakeClock()
    lines, statuses, inputs, spoken = [], [], [], []
    runtime = cli.Runtime(
        cursor=FakeCursor(),
        screens=FakeScreens(screens),
        open_features=None,
        start_input=lambda ctl, metrics, hotkey, out: inputs.append((ctl, hotkey, metrics)) or (lambda: inputs.append("stopped")),
        clock=clock,
        sleep=clock.sleep,
        out=lines.append,
        status=statuses.append,
        announce=spoken.append,
    )
    runtime.stream = FakeStream(runtime, screens)
    runtime.open_features = lambda camera, home: runtime.stream
    runtime.lines, runtime.statuses, runtime.inputs, runtime.spoken = lines, statuses, inputs, spoken
    return runtime


@pytest.fixture
def runtime(screens):
    return make_runtime(screens)


def test_screens_command(runtime, tmp_path):
    assert cli.main(["--home", str(tmp_path), "screens"], runtime) == 0
    assert "BenQ" in runtime.lines[1] and "2560x1440" in runtime.lines[1]


def test_calibrate_command(runtime, tmp_path):
    assert cli.main(["--home", str(tmp_path), "calibrate"], runtime) == 0
    assert (tmp_path / "calibration.json").exists()
    assert runtime.cursor.warps == [s.centre for s in runtime.screens.screens()]


def test_run_calibrates_first_then_tracks(runtime, tmp_path):
    args = cli.build_parser().parse_args(["--home", str(tmp_path), "run"])
    frames = []
    cli.cmd_run(args, runtime, should_stop=lambda: frames.append(1) or len(frames) > 20)
    assert (tmp_path / "calibration.json").exists()
    assert runtime.lines[0].startswith("Calibrating (30 s)")
    ctl, hotkey, _ = runtime.inputs[0]
    assert hotkey == cli.DEFAULT_HOTKEY and runtime.inputs[-1] == "stopped"
    assert runtime.statuses[-1].startswith("gaze: Dell")

    assert runtime.cursor.warps[-1] == DELL.centre
    runtime.cursor.point = (100, 100)
    assert ctl.on_hotkey() == DELL.centre
    assert any("warped to Dell" in line for line in runtime.lines)


def test_run_dry_run_does_not_warp(runtime, tmp_path):
    args = cli.build_parser().parse_args(["--home", str(tmp_path), "run", "--dry-run"])
    frames = []
    cli.cmd_run(args, runtime, should_stop=lambda: frames.append(1) or len(frames) > 20)
    calibration_warps = len(runtime.cursor.warps)
    runtime.cursor.point = (100, 100)
    runtime.inputs[0][0].on_hotkey()
    assert len(runtime.cursor.warps) == calibration_warps
    assert any("would warp" in line for line in runtime.lines)


def test_needs_two_screens(tmp_path, capsys):
    assert cli.main(["--home", str(tmp_path), "calibrate"], make_runtime([LAPTOP])) == 1
    assert "two screens" in capsys.readouterr().err


def test_keyboard_interrupt_is_clean(runtime, tmp_path, capsys):
    def boom(args, rt):
        raise KeyboardInterrupt

    original = cli.COMMANDS["screens"]
    cli.COMMANDS["screens"] = boom
    try:
        assert cli.main(["--home", str(tmp_path), "screens"], runtime) == 0
    finally:
        cli.COMMANDS["screens"] = original
    assert "Stopped" in capsys.readouterr().out


def test_status_line_writes_carriage_return(capsys):
    cli._status_line("gaze: x")
    cli._print("done")
    out = capsys.readouterr().out
    assert out.startswith("\r") and "done" in out


def test_default_runtime_used_when_none(monkeypatch, tmp_path, runtime):
    import glancehop.hardware as hardware

    monkeypatch.setattr(hardware, "default_runtime", lambda: runtime)
    assert cli.main(["--home", str(tmp_path), "screens"]) == 0


def test_default_runtime_error_is_reported(monkeypatch, tmp_path, capsys):
    import glancehop.hardware as hardware

    def fail():
        raise GlanceHopError("no mac")

    monkeypatch.setattr(hardware, "default_runtime", fail)
    assert cli.main(["--home", str(tmp_path), "screens"]) == 1
    assert "no mac" in capsys.readouterr().err


def test_run_prints_and_saves_session_report(runtime, tmp_path):
    args = cli.build_parser().parse_args(["--home", str(tmp_path), "run"])
    frames = []
    cli.cmd_run(args, runtime, should_stop=lambda: frames.append(1) or len(frames) > 20)
    metrics = runtime.inputs[0][2]
    metrics.on_click(DELL.centre, True)
    assert any("GlanceHop report: this session" in line for line in runtime.lines)
    assert (tmp_path / "sessions.jsonl").read_text().count("\n") == 1


def test_report_command(runtime, tmp_path):
    assert cli.main(["--home", str(tmp_path), "report"], runtime) == 0
    assert runtime.lines[-1].startswith("No sessions yet")
    args = cli.build_parser().parse_args(["--home", str(tmp_path), "run"])
    for _ in range(2):
        frames = []
        cli.cmd_run(args, runtime, should_stop=lambda: frames.append(1) or len(frames) > 20)
    runtime.lines.clear()
    assert cli.main(["--home", str(tmp_path), "report"], runtime) == 0
    assert runtime.lines[0].startswith("GlanceHop report: last session")
    assert runtime.lines[1].startswith("GlanceHop report: all 2 sessions")


def test_face_back_after_break_recalibrates(runtime, tmp_path):
    args = cli.build_parser().parse_args(["--home", str(tmp_path), "run", "--break-after", "1"])
    frames = []

    def should_stop():
        frames.append(1)
        runtime.stream.blank = 20 <= len(frames) < 60
        return len(frames) > 80

    cli.cmd_run(args, runtime, should_stop=should_stop)
    assert any(line.startswith("\nWelcome back") for line in runtime.lines)
    assert any(line.startswith("Calibrating (10 s)") for line in runtime.lines)
    assert runtime.spoken.count("Welcome back") == 1
    assert runtime.spoken.count("Calibration done") == 2


def test_failed_recalibration_keeps_previous(runtime, tmp_path):
    args = cli.build_parser().parse_args(["--home", str(tmp_path), "run"])
    metrics = cli.SessionMetrics(runtime.screens.screens(), runtime.clock, lambda: None, lambda: False)
    state = cli._RunState(args, runtime, runtime.screens.screens(), lambda: runtime.clock.sleep(0.1), metrics,
                          cli.NullDebugLog(), engine=object())
    cli._recalibrate_after_break(state)
    assert "Keeping the previous calibration" in runtime.lines[-1]


def test_run_debug_writes_csv(runtime, tmp_path):
    args = cli.build_parser().parse_args(["--home", str(tmp_path), "run", "--debug", "--break-after", "1"])
    frames = []

    def should_stop():
        frames.append(1)
        runtime.stream.blank = 20 <= len(frames) < 60
        return len(frames) > 80

    cli.cmd_run(args, runtime, should_stop=should_stop)
    logs = list((tmp_path / "debug").glob("run-*.csv"))
    assert len(logs) == 1
    rows = logs[0].read_text().splitlines()
    assert rows[0].startswith("t,faces,yaw,pitch,iris_x,iris_y,d:Built-in,d:BenQ,d:Dell,raw,stable,event")
    assert any(",recalibrate" in r for r in rows)
    assert any(",1,-" in r or ",1," in r for r in rows[1:])
    assert any(line.startswith("Debug log:") for line in runtime.lines)


def test_first_start_full_then_short_check(runtime, tmp_path):
    args = cli.build_parser().parse_args(["--home", str(tmp_path), "run"])
    for _ in range(2):
        frames = []
        cli.cmd_run(args, runtime, should_stop=lambda: frames.append(1) or len(frames) > 20)
    calibrating = [line for line in runtime.lines if line.startswith("Calibrating")]
    assert calibrating[0].startswith("Calibrating (30 s)") and calibrating[1].startswith("Calibrating (10 s)")
    assert any(line.startswith("Saved calibration fits") for line in runtime.lines)
    assert len((tmp_path / "calibrations.jsonl").read_text().splitlines()) == 1


def test_check_that_does_not_fit_falls_back_to_full(runtime, tmp_path):
    assert cli.main(["--home", str(tmp_path), "calibrate"], runtime) == 0
    CENTRES[LAPTOP.id], CENTRES[DELL.id] = CENTRES[DELL.id], CENTRES[LAPTOP.id]
    try:
        args = cli.build_parser().parse_args(["--home", str(tmp_path), "run"])
        frames = []
        cli.cmd_run(args, runtime, should_stop=lambda: frames.append(1) or len(frames) > 20)
    finally:
        CENTRES[LAPTOP.id], CENTRES[DELL.id] = CENTRES[DELL.id], CENTRES[LAPTOP.id]
    calibrating = [line for line in runtime.lines if line.startswith("Calibrating")]
    assert [line[:17] for line in calibrating] == ["Calibrating (30 s", "Calibrating (10 s", "Calibrating (30 s"]
    assert any(line.startswith("The check does not match") for line in runtime.lines)
    assert "Full calibration" in runtime.spoken
    assert len((tmp_path / "calibrations.jsonl").read_text().splitlines()) == 2


def test_full_flag_ignores_history(runtime, tmp_path):
    assert cli.main(["--home", str(tmp_path), "calibrate"], runtime) == 0
    args = cli.build_parser().parse_args(["--home", str(tmp_path), "run", "--full"])
    frames = []
    cli.cmd_run(args, runtime, should_stop=lambda: frames.append(1) or len(frames) > 20)
    calibrating = [line for line in runtime.lines if line.startswith("Calibrating")]
    assert all(line.startswith("Calibrating (30 s)") for line in calibrating)
    assert len((tmp_path / "calibrations.jsonl").read_text().splitlines()) == 2
