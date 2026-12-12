# GlanceHop

Look at a screen and the cursor jumps to its centre. GlanceHop uses only the webcam, and all processing stays on your Mac.

**Download the Mac app:** [aditya1910.github.io/glancehop](https://aditya1910.github.io/glancehop). If it helps you, [buy me a coffee](https://buymeacoffee.com/aditya1910).

macOS 13+ on Apple silicon. The command-line version needs Python 3.11 or 3.12. See [DESIGN.md](DESIGN.md) for how it works.

## Mac app (DMG)

1. Download `GlanceHop-<version>.dmg`, open it and drag **GlanceHop** to **Applications**.
2. The app is not signed with an Apple Developer ID. The first time, open it, then go to **System Settings > Privacy & Security** and click **Open Anyway**.
3. Allow **Camera** when macOS asks. Allow **GlanceHop** under **Accessibility** and **Input Monitoring** too (for the error report and the hotkey), then quit and reopen GlanceHop.

GlanceHop has no window and no Dock icon. It is the eye icon in the menu bar:

| Menu item | What it does |
|---|---|
| status line | what GlanceHop does now: calibrating, looking at a screen, paused, or an error |
| Stop / Start tracking | stops and starts the camera |
| Recalibrate (10 s check) | runs the start check again (a full calibration if no saved one matches) |
| Full calibration (30 s) | ignores the saved calibration |
| Show report | error report for the last session and all sessions |
| Open log | `~/.glancehop/app.log`, everything the app printed |
| Debug log (next start) | writes the per-frame CSV from the next start |

Settings and data are in `~/.glancehop/`, the same as the command-line version. Each new build of the unsigned app counts as a new app for macOS, so after an update you may need to allow the permissions again.

To build the DMG yourself (Apple silicon):

```sh
source .venv/bin/activate
pip install -e ".[dev,app]"
./packaging/build_dmg.sh        # dist/GlanceHop-0.1.0.dmg
```

## Setup (command line)

```sh
cd ~/work/A-projects/glancehop
/usr/local/bin/python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

The first run downloads the MediaPipe face model (3.7 MB) and hand model (7.8 MB) to `~/.glancehop/models/`.

## macOS permissions

GlanceHop does not change these settings. Grant them yourself in **System Settings > Privacy & Security**, to the terminal app you run it from (iTerm or Terminal):

| Setting | Why |
|---|---|
| **Camera** | to read the webcam |
| **Accessibility** | to watch clicks and cursor moves for the error report |
| **Input Monitoring** | for the hotkey (keyboard listener) |

After you grant a permission, quit and reopen the terminal app. If macOS lists the Python binary itself (`/Library/Frameworks/Python.framework/Versions/3.12/bin/python3.12`), allow that too.

## Run

```sh
python -m glancehop run          # calibrate (30 s first time, 10 s check after), then live gaze screen + cursor jumps
python -m glancehop report       # error-rate report: last session + all sessions
python -m glancehop screens      # list screens
python -m glancehop calibrate    # calibrate only
```

`run` calibrates first, every time: your Mac says "Look at the laptop", "Look at the left monitor" (and so on), the cursor moves to that screen's centre, and you look there until the next name. The 30 s are split over all screens (2 screens: 15 s each, of which up to 3 s is to turn). It says "Calibration done", then tracking starts.

Full 30 s calibrations are kept in `~/.glancehop/calibrations.jsonl`. The first start, or a start with different screens or screen positions, takes the full 30 s. After that a start takes a 10 s check: it only measures how far your head moved since the last full calibration (for example 3 degrees lower) and shifts all screens by that amount. How far apart the screens are stays from the full calibration. If the check does not fit (a screen is too far from where it should be, or the screens look swapped), your Mac says "Full calibration" and does the 30 s again. After a break, the same check runs. `run --full` forces the full 30 s (for example after you move the desk); `--quick-seconds 15` changes the 10 s. During `run`, the status line shows the gaze screen and the raw label for each frame (`no face` or `away` when no screen matches). When you look at another screen, the cursor jumps once to its centre. After that the cursor is yours until you look at a different screen. **Cmd+Opt+G** jumps to the centre of the screen you look at again. Ctrl+C stops.

Options:
- `--camera N`: camera index. The default is 0. If your iPhone (Continuity Camera) takes index 0, use `--camera 1`.
- `run --dry-run`: print the warps but do not move the cursor.
- `run --debug`: write one CSV row per frame (head/eye values, distance to each screen, decision, jumps, recalibrations) to `~/.glancehop/debug/run-<time>.csv`. The path is printed at start and exit.
- `run --dwell 0.2`: wait longer before a jump (fewer false jumps). The default is 0.1 s.
- `run --hotkey "<ctrl>+<alt>+g"`: a different hotkey (pynput format).
- `--seconds 10`: a shorter or longer calibration for all screens together (default 30 s).

## Error report

When `run` stops (Ctrl+C), it prints a report for the session and saves it to `~/.glancehop/sessions.jsonl`. `python -m glancehop report` prints the last session and the total of all sessions.

- **Wrong-jump rate**: jumps that you undid, because you moved the cursor out of the new screen within 3 s. A click on the new screen within 5 s marks the jump as confirmed.
- **Missed jumps**: you moved the cursor to another screen yourself, with no jump before it. A drag does not count.
- **Gaze at clicks**: at a click you look at the cursor, so this shows how often the detected screen was the clicked screen (per screen too).

The report needs Accessibility access. Without it, the report says that no mouse events arrived. Dry runs do not count jumps.

## Tips

- Spoken names come from the arrangement in System Settings > Displays: `the laptop`, then `the monitor` (one external), `the left/right monitor` or `the top/bottom monitor` (two), `left/middle/right` (three), `monitor N from the left` (more). Two monitors of the same model are fine. If the names do not match your desk, fix the arrangement there.
- **Breaks**: after more than 30 s with no face in view, a 10 s recalibration starts when a face comes back ("Welcome back"). This covers another person sitting down, glasses put on or taken off, and a moved chair. `--break-after 60` changes the 30 s. If the recalibration fails, the previous calibration stays.
- **Hand on face**: when a hand covers part of your face (mouth, chin, cheek), the head turn (yaw) becomes unreliable. GlanceHop keeps tracking from your eyes and head pitch only, and waits 0.3 s instead of 0.1 s before a jump (status `(hand on face)`). Single frames where the head seems to turn impossibly fast (over 400°/s) are ignored too.
- With more than one face in view, GlanceHop pauses (status `paused`) and never moves the cursor. It resumes when only one face is left. Calibration ignores frames with more than one face.
- Sit as you usually do when `run` starts. If you move your chair or the laptop, restart `run`.
- Calibration prints how far apart the screens are. Below 4, the cursor may jump between them: restart `run` and turn your head a little towards each screen, not only your eyes.

## Tests

```sh
python -m pytest --cov
```

The tests use fakes for the camera, cursor and screens. Hardware-only modules (`hardware.py`, `mac.py`) are left out of coverage.

## Licence

MIT. See [LICENSE](LICENSE).
