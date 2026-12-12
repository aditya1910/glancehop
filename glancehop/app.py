"""Menu-bar app logic: runs `glancehop run` in a background thread and turns its output into a short status."""

import threading
import traceback
from dataclasses import replace
from pathlib import Path
from typing import Callable, Optional

from . import cli
from .errors import GlanceHopError

STOPPED = "Stopped"


class SessionStopped(Exception):
    """Raised from a camera read when the user stops tracking, so it also ends a calibration early."""


class _StoppableStream:
    def __init__(self, stream, stop: threading.Event):
        self._stream, self._stop = stream, stop

    def read(self):
        if self._stop.is_set():
            raise SessionStopped
        return self._stream.read()

    def __enter__(self):
        self._stream.__enter__()
        return self

    def __exit__(self, *exc):
        return self._stream.__exit__(*exc)


def status_from_engine(line: str) -> str:
    """'gaze: BenQ   frame: BenQ' -> 'Looking at BenQ'."""
    if line.startswith("gaze: paused"):
        return "Paused" + line[len("gaze: paused"):]
    name = line[len("gaze: "):].split(" frame:")[0].strip()
    return "No screen" if name == "-" else f"Looking at {name}"


def status_from_output(line: str) -> Optional[str]:
    """Calibration and start lines that should show in the menu; None for lines that only go to the log."""
    if line.startswith("[") and "] Look at " in line:
        return "Calibrating: " + line.split("] ", 1)[1].split(" (")[0].lower()
    if line.startswith("Calibrating"):
        return "Calibrating..."
    if line.startswith("Running."):
        return "Tracking"
    return None


class Tracker:
    """Starts and stops tracking sessions. `on_status` is called from the worker thread."""

    def __init__(self, make_runtime: Callable[[], cli.Runtime], home: Path, on_status: Callable[[str], None]):
        self._make_runtime = make_runtime
        self.home = home
        self.log_path = home / "app.log"
        self._on_status = on_status
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.debug = False

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self, full: bool = False) -> None:
        self.stop()
        argv = ["--home", str(self.home), "run"] + (["--full"] if full else []) + (["--debug"] if self.debug else [])
        args = cli.build_parser().parse_args(argv)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, args=(args, self._stop), name="glancehop", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        if self.running:
            self._stop.set()
            self._thread.join(timeout)

    def report(self) -> Path:
        lines: list[str] = []
        runtime = replace(self._make_runtime(), out=lines.append)
        cli.cmd_report(cli.build_parser().parse_args(["--home", str(self.home), "report"]), runtime)
        path = self.home / "report.txt"
        path.write_text("\n".join(lines) + "\n")
        return path

    def _log(self, text: str) -> None:
        self.home.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a") as fh:
            fh.write(text.rstrip("\n").lstrip("\n") + "\n")

    def _out(self, text: str) -> None:
        self._log(text)
        status = status_from_output(text.strip())
        if status:
            self._on_status(status)

    def _runtime(self, stop: threading.Event) -> cli.Runtime:
        base = self._make_runtime()
        opener = base.open_features
        return replace(base, out=self._out, status=lambda line: self._on_status(status_from_engine(line)),
                       open_features=lambda camera, home: _StoppableStream(opener(camera, home), stop))

    def _run(self, args, stop: threading.Event) -> None:
        final = STOPPED
        try:
            cli.cmd_run(args, self._runtime(stop), should_stop=stop.is_set)
        except SessionStopped:
            pass
        except GlanceHopError as exc:
            self._log(f"error: {exc}")
            final = f"Error: {exc}"
        except Exception:  # noqa: BLE001 - a worker crash must reach the menu, not vanish with the thread
            self._log(traceback.format_exc())
            final = f"Error: see {self.log_path}"
        self._on_status(final)
