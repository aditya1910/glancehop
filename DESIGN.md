# GlanceHop design (prototype v0.1)

## Goal
Move the mouse cursor to the screen you look at. Only the webcam is used, and all processing is on-device. macOS first; Windows later.

Gap in prior art: Eyeware Sense and Tobii Mouse Warp are Windows only, and Tobii needs special hardware. Eyeshift and gazectl move only keyboard focus. LookFlow is a paid App Store app. GlanceHop is free, uses only the webcam, moves the cursor itself, and will run on Mac and Windows.

## Target setup
MacBook Pro (M4 Pro) on the left, BenQ 27" landscape in the middle, Dell 24" portrait on the right. Camera: the MacBook's built-in camera, at the far left. The screens are far apart in angle, so head pose alone separates them well.

## Pipeline (per frame, 30 fps)
```
camera (OpenCV) -> MediaPipe Face Landmarker -> features -> nearest centroid -> smoother -> gaze screen
                                                                                              |
hotkey (pynput) ----------------------------------------------------------------> warp controller -> Quartz warp
```

1. **Features** (`features.py`): head yaw and pitch from the facial transformation matrix, plus iris position inside each eye (x, y), averaged over both eyes. Four numbers.
2. **Calibration** (`calibrate.py`): runs at the start of every `run`. The cursor moves to each screen's centre as a cue. A voice cue (`say`) names each screen by position ("the laptop", "the left monitor"), from the macOS arrangement, so identical monitors are clear. 30 s are split over all screens; for each screen, 45% of its share (at most 3 s) is to turn and settle, and the rest records samples. One centroid is stored per screen. Each feature is divided by its pooled within-screen spread, so noisy features count less. The result is also saved to `~/.glancehop/calibration.json` for inspection.
3. **Classify** (`classifier.py`): the nearest centroid in scaled units. If the distance is more than 8, the result is "away" (desk, phone), and no screen counts. Hysteresis: the current gaze screen wins unless another screen is closer by 0.5. Calibration warns when two centroids are less than 4 apart.
4. **Smooth** (`smoothing.py`): a label must hold at least 60% of the frames in the last 150 ms, and stay that way for 100 ms (`--dwell`), before it becomes the gaze screen. After 1 s with no face, the gaze screen is cleared.
5. **Trigger** (`trigger.py`): when the gaze screen changes, the cursor warps once to the centre of the new screen (if it is not already there). While the gaze stays on that screen, the cursor is free. Looking away and back to the same screen does not warp. While the left button is held (drag), the warp waits until release. The hotkey (default Cmd+Opt+G) warps to the gaze screen's centre again.

6. **More than one face**: the tracker looks for up to 2 faces. With 2, the frame is `MULTIPLE_FACES`: the smoother is reset, the gaze is cleared and no warp happens. Calibration skips those frames.

7. **Error report** (`metrics.py`): a passive pynput mouse watcher counts wrong jumps (cursor moved out of the target within 3 s), confirmed jumps (click on the target within 5 s), missed jumps (manual screen crossing, not during a drag), and gaze agreement at each click. Sessions are appended to `~/.glancehop/sessions.jsonl`; `report` prints the last one and the total. This is step 1 towards self-learning: clicks are free labels.

8. **Breaks** (`BreakWatcher`): more than 30 s (`--break-after`) with no face, then a face → 10 s recalibration with a "Welcome back" cue. Covers a different person, glasses on/off and posture changes, without face recognition. Mouse metrics are suspended during it. Two faces do not count as no face.

9. **Hand on face**: the MediaPipe Hand Landmarker runs on frames with one face. If a hand's box covers at least 2% of the face box, the frame is `HandOnFace(features)`: classification uses only pitch, iris_x and iris_y (yaw is disturbed by the hand; measured on 2026-12-05: eye values moved ≤0.04 with a hand, yaw std rose from 1.4° to 6.7°), dwell is 0.3 s, and the jump filter is skipped. Calibration skips these frames. A jump filter rejects frames whose yaw/pitch moved faster than 400°/s from the last accepted frame; two agreeing frames accept a real fast turn. Cost: about 10 ms per frame extra (33 ms per frame total measured).

10. **Calibration history** (`history.py`): only full calibrations are appended to `~/.glancehop/calibrations.jsonl`; they match only when the display ids and their bounds are the same as now. With a match, `run` (and the return from a break) does a 10 s check and shifts the latest full calibration by the mean offset between check and saved centroids (posture). Shape and scale stay from the full calibration, because a short calibration has too few settled samples to trust them. The check fits when every screen's residual after the shift, in scaled units, is at most half the smallest separation between saved screens; otherwise a full calibration runs. Older `quick` entries are ignored.

## Boundaries
Hardware sits behind small interfaces, so the logic is tested with fakes and a Windows backend can be added:
- `Cursor`: `position()`, `warp(point)`. Mac: `CGWarpMouseCursorPosition` + `CGAssociateMouseAndMouseCursorPosition` (`mac.py`). Windows later: `SetCursorPos`.
- Screens provider: `screens() -> [Screen]`. Mac: `CGGetActiveDisplayList` + `CGDisplayBounds` (top-left global points), names from `NSScreen`.
- Feature stream: `read() -> features | None` (`hardware.py`: OpenCV + MediaPipe).
- Cursor `pressed()`: left-button state from `CGEventSourceButtonState` (no permission needed).
- Input: `start_input(controller, hotkey)` with pynput (hotkey only).

All coordinates are global desktop points with the origin at the top-left of the main display, y down (Quartz convention; pynput uses the same).

## Not in v0.1
Menu-bar app, auto start, code signing, packaging, Windows port, k-NN or a learned model, online re-calibration.

## Risks
- **Lighting and glasses** can make iris features noisy. Head pose usually carries the signal for screens this far apart.
- **Posture change** after calibration moves the centroids. Fix: restart `run`, which calibrates again. Later: adapt the centroids slowly during use.
- **Continuity Camera**: the iPhone can take camera index 0. Use `--camera 1` if that happens.

## Mac app

`menubar.py` is an AppKit status item (no Dock icon, `LSUIElement`). `app.Tracker` runs the same `cmd_run` in a worker thread, sends its output to `~/.glancehop/app.log`, and turns status lines into a short menu title. Stop sets an event; the camera stream then raises on the next read, so a stop also ends a calibration. Camera access is asked on the main thread through AVFoundation, because OpenCV cannot ask from a worker thread (`OPENCV_AVFOUNDATION_SKIP_AUTH=1`). PyInstaller (`packaging/GlanceHop.spec`) bundles Python, MediaPipe and both models; `packaging/build_dmg.sh` makes an unsigned, ad-hoc signed DMG.
