import numpy as np

from glancehop.classifier import NearestCentroid, fit
from glancehop.features import MULTIPLE_FACES, HandOnFace
from glancehop.engine import BreakWatcher, DryRunCursor, GazeEngine, Pacer, run_loop
from glancehop.smoothing import GazeSmoother
from glancehop.trigger import WarpController

from .conftest import BENQ, DELL, LAPTOP, FakeCursor

CENTRES = {LAPTOP: [-10, 15, 0.5, 0.7], BENQ: [10, 0, 0.5, 0.5], DELL: [40, 0, 0.6, 0.5]}


def make_engine(screens, cursor, clock, status):
    rng = np.random.default_rng(3)
    samples = {s: [np.array(c) + rng.normal(0, 0.3, 4) * [1, 1, 0.01, 0.01] for _ in range(20)] for s, c in CENTRES.items()}
    controller = WarpController(screens, cursor)
    return GazeEngine(NearestCentroid(fit(samples)), GazeSmoother(), controller, screens, status), controller


def test_pacer_limits_rate(clock):
    pacer = Pacer(10, clock, clock.sleep)
    start = clock()
    for _ in range(5):
        pacer.wait()
    assert clock() - start >= 0.4 - 1e-9


def test_pacer_no_sleep_when_slow(clock):
    slept = []
    pacer = Pacer(10, clock, slept.append)
    pacer.wait()
    clock.advance(1)
    pacer.wait()
    assert slept == []


def test_engine_sets_gaze_and_warps(screens, cursor, clock):
    statuses = []
    engine, controller = make_engine(screens, cursor, clock, statuses.append)
    for _ in range(12):
        clock.advance(1 / 15)
        engine.step(clock(), CENTRES[DELL])
    assert engine.step(clock(), CENTRES[DELL]) == DELL.id
    assert statuses[-1].startswith("gaze: Dell")
    assert cursor.warps == [DELL.centre]


def test_engine_status_for_no_face_and_away(screens, cursor, clock):
    statuses = []
    engine, _ = make_engine(screens, cursor, clock, statuses.append)
    engine.step(clock(), None)
    engine.step(clock(), None)
    engine.step(clock(), [10, -80, 0.5, 0.5])
    assert len(statuses) == 2
    assert "no face" in statuses[0] and "away" in statuses[1]


def test_run_loop_stops(screens, cursor, clock):
    engine, _ = make_engine(screens, cursor, clock, lambda _: None)
    calls = []
    run_loop(engine, lambda: calls.append(1), clock, should_stop=lambda: len(calls) >= 3)
    assert len(calls) == 3


def test_dry_run_cursor_does_not_move():
    real = FakeCursor((5, 5))
    lines = []
    dry = DryRunCursor(real, lines.append)
    dry.warp((10, 20))
    assert real.warps == [] and dry.position() == (5, 5) and not dry.pressed()
    assert "would warp to (10, 20)" in lines[0]


def test_multiple_faces_pause_and_never_warp(screens, cursor, clock):
    statuses = []
    engine, _ = make_engine(screens, cursor, clock, statuses.append)
    for _ in range(30):
        clock.advance(1 / 15)
        assert engine.step(clock(), MULTIPLE_FACES) is None
    assert cursor.warps == []
    assert statuses == ["gaze: paused (more than one face)"]


def test_second_face_cancels_pending_switch(screens, cursor, clock):
    engine, _ = make_engine(screens, cursor, clock, lambda _: None)
    for features in [CENTRES[DELL]] * 2 + [MULTIPLE_FACES] + [CENTRES[DELL]] * 2:
        clock.advance(1 / 15)
        engine.step(clock(), features)
    assert cursor.warps == []


def test_break_watcher():
    w = BreakWatcher(30, now=0)
    assert not w.update(10, None)
    assert not w.update(20, [1])
    assert not w.update(45, None)
    assert not w.update(51, None)
    assert w.update(52, [1])
    assert not w.update(53, [1])


def test_multiple_faces_are_not_a_break():
    w = BreakWatcher(30, now=0)
    assert not w.update(40, MULTIPLE_FACES)
    assert not w.update(41, [1])


def test_run_loop_interrupt_skips_engine(screens, cursor, clock):
    statuses = []
    engine, _ = make_engine(screens, cursor, clock, statuses.append)
    calls = []
    run_loop(engine, lambda: calls.append(1), clock, should_stop=lambda: len(calls) >= 3,
             interrupt=lambda now, features: True)
    assert statuses == []


def test_set_classifier_resets_gaze(screens, cursor, clock):
    engine, _ = make_engine(screens, cursor, clock, lambda _: None)
    for _ in range(12):
        clock.advance(1 / 15)
        engine.step(clock(), CENTRES[DELL])
    engine.set_classifier(engine._classifier)
    assert engine._smoother.stable is None


def test_hand_on_face_tracks_without_yaw_and_waits_longer(screens, cursor, clock):
    statuses = []
    engine, _ = make_engine(screens, cursor, clock, statuses.append)
    dell_with_bad_yaw = HandOnFace(np.array([10, 0, 0.6, 0.5]))
    results = []
    for _ in range(12):
        clock.advance(1 / 30)
        results.append(engine.step(clock(), dell_with_bad_yaw))
    assert results[5] is None
    assert results[-1] == DELL.id
    assert cursor.warps == [DELL.centre]
    assert statuses[-1].endswith("(hand on face)")


def test_sudden_head_jump_is_ignored(screens, cursor, clock):
    records = []
    engine, controller = make_engine(screens, cursor, clock, lambda _: None)
    engine._record = lambda *a, **kw: records.append(kw.get("note", ""))
    for features in [CENTRES[LAPTOP]] * 15 + [CENTRES[DELL]] + [CENTRES[LAPTOP]] * 3:
        clock.advance(1 / 30)
        engine.step(clock(), features)
    assert records.count("jump ignored") == 1
    assert cursor.warps == []
