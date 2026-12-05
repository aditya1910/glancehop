import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from .calibrate import GOOD_SEPARATION, calibrate_screens
from .classifier import Calibration, NearestCentroid, save_calibration, separations
from .debuglog import DebugLog, NullDebugLog, debug_log_path
from .engine import BreakWatcher, DryRunCursor, GazeEngine, Pacer, run_loop
from .errors import CalibrationError, GlanceHopError
from .geometry import Point, Screen
from .history import append_history, combine_calibrations, load_history, matching
from .metrics import SessionMetrics, append_session, combine, format_report, load_sessions
from .smoothing import GazeSmoother
from .trigger import WarpController

DEFAULT_HOME = Path.home() / ".glancehop"
DEFAULT_HOTKEY = "<cmd>+<alt>+g"
FPS = 30
DEFAULT_DWELL = 0.1
DEFAULT_CALIBRATION_SECONDS = 30.0
DEFAULT_QUICK_SECONDS = 5.0
DEFAULT_BREAK_AFTER = 30.0
RECALIBRATION_SECONDS = 10.0


def _print(text: str) -> None:
    print(text, flush=True)


def _status_line(text: str) -> None:
    sys.stdout.write("\r\033[K" + text)
    sys.stdout.flush()


@dataclass
class Runtime:
    cursor: Any
    screens: Any
    open_features: Callable[[int, Path], Any]
    start_input: Callable[[WarpController, SessionMetrics, str, Callable[[str], None]], Callable[[], None]]
    clock: Callable[[], float]
    sleep: Callable[[float], None]
    out: Callable[[str], None] = field(default=_print)
    status: Callable[[str], None] = field(default=_status_line)
    announce: Callable[[str], None] = field(default=lambda _: None)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="glancehop", description="Move the cursor to the screen you look at.")
    parser.add_argument("--home", type=Path, default=DEFAULT_HOME, help="config folder (default ~/.glancehop)")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("screens", help="list connected screens")
    sub.add_parser("report", help="error-rate report: last session and all sessions")
    cal = sub.add_parser("calibrate", help="look at each screen to record where it is")
    run = sub.add_parser("run", help="calibrate, then track gaze and warp the cursor")
    for cmd in (cal, run):
        cmd.add_argument("--camera", type=int, default=0, help="OpenCV camera index (default 0)")
        cmd.add_argument("--seconds", type=float, default=DEFAULT_CALIBRATION_SECONDS,
                         help=f"full calibration time for all screens together (default {DEFAULT_CALIBRATION_SECONDS:.0f})")
    run.add_argument("--quick-seconds", type=float, default=DEFAULT_QUICK_SECONDS,
                     help=f"start calibration when earlier calibrations exist (default {DEFAULT_QUICK_SECONDS:.0f})")
    run.add_argument("--full", action="store_true", help="ignore earlier calibrations and do the full calibration")
    run.add_argument("--hotkey", default=DEFAULT_HOTKEY, help=f"pynput hotkey (default {DEFAULT_HOTKEY})")
    run.add_argument("--dry-run", action="store_true", help="print warps instead of moving the cursor")
    run.add_argument("--break-after", type=float, default=DEFAULT_BREAK_AFTER,
                     help=f"seconds with no face that count as a break; a returning face is recalibrated "
                          f"for {RECALIBRATION_SECONDS:.0f} s (default {DEFAULT_BREAK_AFTER:.0f})")
    run.add_argument("--debug", action="store_true",
                     help="write a per-frame CSV (features, distance to each screen, decisions) to ~/.glancehop/debug/")
    run.add_argument("--dwell", type=float, default=DEFAULT_DWELL,
                     help=f"seconds a new screen must hold before the cursor jumps (default {DEFAULT_DWELL})")
    return parser


def _connected_screens(runtime: Runtime) -> list[Screen]:
    screens = runtime.screens.screens()
    if len(screens) < 2:
        raise GlanceHopError("GlanceHop needs at least two screens.")
    return screens


def _paced_reader(stream, runtime: Runtime):
    pacer = Pacer(FPS, runtime.clock, runtime.sleep)

    def read():
        pacer.wait()
        return stream.read()

    return read


def cmd_screens(args, runtime: Runtime) -> int:
    for screen in runtime.screens.screens():
        x, y, w, h = screen.bounds
        runtime.out(f"{screen.id:>12}  {screen.name:<28} x={x:.0f} y={y:.0f} {w:.0f}x{h:.0f}")
    return 0


def _calibrate(args, runtime: Runtime, screens: list[Screen], read, seconds: Optional[float] = None) -> Calibration:
    seconds = seconds or args.seconds
    runtime.out(f"Calibrating ({seconds:.0f} s). Sit as usual. Look at each screen when your Mac names it.")
    calibration = calibrate_screens(
        screens, read, runtime.cursor, runtime.clock, runtime.out, seconds, announce=runtime.announce
    )
    save_calibration(calibration, args.home / "calibration.json")
    return calibration


def _history_path(args) -> Path:
    return args.home / "calibrations.jsonl"


def _start_calibration(args, runtime: Runtime, screens: list[Screen], read) -> Calibration:
    """Full calibration the first time; after that a quick one combined with recent calibrations."""
    earlier = matching(load_history(_history_path(args)), screens)
    if args.full or not earlier:
        calibration = _calibrate(args, runtime, screens, read)
        append_history(_history_path(args), calibration, "full")
        return calibration
    fresh = _calibrate(args, runtime, screens, read, args.quick_seconds)
    append_history(_history_path(args), fresh, "quick")
    combined = combine_calibrations(fresh, earlier)
    save_calibration(combined, args.home / "calibration.json")
    used = min(len(earlier), 9)
    runtime.out(f"Combined with {used} earlier calibration{'s' if used != 1 else ''}:")
    for name_a, name_b, dist in separations(combined):
        runtime.out(f"  {name_a} vs {name_b}: {dist:.1f} apart (want {GOOD_SEPARATION:.0f}+)")
    return combined


def cmd_calibrate(args, runtime: Runtime) -> int:
    screens = _connected_screens(runtime)
    with runtime.open_features(args.camera, args.home) as stream:
        calibration = _calibrate(args, runtime, screens, _paced_reader(stream, runtime))
    append_history(_history_path(args), calibration, "full")
    runtime.out("Calibration saved.")
    return 0


@dataclass
class _RunState:
    args: Any
    runtime: Runtime
    screens: list[Screen]
    read: Callable[[], Any]
    metrics: SessionMetrics
    debug: Any
    engine: Optional[GazeEngine] = None


def _warp_logger(state: _RunState) -> Callable[[Screen, Point], None]:
    def log(screen: Screen, point: Point) -> None:
        state.runtime.out(f"\nwarped to {screen.name} ({point[0]:.0f}, {point[1]:.0f})")
        state.debug.event(f"warp:{screen.name}")
        # A dry run does not move the cursor, so its jumps would all look wrong.
        if not state.args.dry_run:
            state.metrics.record_warp(screen, point)

    return log


def _sessions_path(args) -> Path:
    return args.home / "sessions.jsonl"


def _finish_session(state: _RunState) -> None:
    summary = state.metrics.summary()
    append_session(_sessions_path(state.args), summary)
    state.runtime.out("\n" + format_report(summary, "this session"))
    state.debug.close()
    if state.debug.path:
        state.runtime.out(f"Debug log: {state.debug.path}")


def _recalibrate_after_break(state: _RunState) -> None:
    state.runtime.out("\nWelcome back. Recalibrating, because the person or the glasses may have changed.")
    state.runtime.announce("Welcome back")
    state.debug.event("recalibrate")
    with state.metrics.suspended():
        try:
            calibration = _calibrate(state.args, state.runtime, state.screens, state.read, RECALIBRATION_SECONDS)
        except CalibrationError as exc:
            state.runtime.out(f"Recalibration failed ({exc}). Keeping the previous calibration.")
            return
    state.engine.set_classifier(NearestCentroid(calibration))


def _break_interrupt(state: _RunState) -> Callable[[float, object], bool]:
    watcher = BreakWatcher(state.args.break_after, state.runtime.clock())

    def interrupt(now: float, features) -> bool:
        if not watcher.update(now, features):
            return False
        _recalibrate_after_break(state)
        return True

    return interrupt


def _open_debug_log(args, runtime: Runtime, screens: list[Screen]):
    if not args.debug:
        return NullDebugLog()
    log = DebugLog(debug_log_path(args.home), screens, runtime.clock)
    runtime.out(f"Debug log: {log.path}")
    return log


def cmd_run(args, runtime: Runtime, should_stop: Optional[Callable[[], bool]] = None) -> int:
    screens = _connected_screens(runtime)
    cursor = DryRunCursor(runtime.cursor, runtime.out) if args.dry_run else runtime.cursor
    with runtime.open_features(args.camera, args.home) as stream:
        read = _paced_reader(stream, runtime)
        calibration = _start_calibration(args, runtime, screens, read)
        controller: Optional[WarpController] = None
        metrics = SessionMetrics(screens, runtime.clock, lambda: controller.gaze, runtime.cursor.pressed)
        state = _RunState(args, runtime, screens, read, metrics, _open_debug_log(args, runtime, screens))
        controller = WarpController(screens, cursor, on_warp=_warp_logger(state))
        state.engine = GazeEngine(NearestCentroid(calibration), GazeSmoother(dwell=args.dwell), controller,
                                  screens, runtime.status, record=state.debug.frame)
        stop_input = runtime.start_input(controller, metrics, args.hotkey, runtime.out)
        runtime.out(f"Running. Look at a screen and the cursor jumps to its centre ({args.hotkey} jumps again). Ctrl+C stops.")
        try:
            run_loop(state.engine, read, runtime.clock, should_stop or (lambda: False), _break_interrupt(state))
        finally:
            stop_input()
            _finish_session(state)
    return 0


def cmd_report(args, runtime: Runtime) -> int:
    sessions = load_sessions(_sessions_path(args))
    if not sessions:
        runtime.out("No sessions yet. Run: python -m glancehop run")
        return 0
    runtime.out(format_report(sessions[-1], "last session"))
    runtime.out(format_report(combine(sessions), f"all {len(sessions)} sessions"))
    return 0


COMMANDS = {"screens": cmd_screens, "calibrate": cmd_calibrate, "run": cmd_run, "report": cmd_report}


def main(argv: Optional[list[str]] = None, runtime: Optional[Runtime] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if runtime is None:
            from .hardware import default_runtime

            runtime = default_runtime()
        return COMMANDS[args.command](args, runtime)
    except GlanceHopError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nStopped.")
        return 0
