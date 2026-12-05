import pytest

from glancehop.metrics import SessionMetrics, append_session, combine, format_report, load_sessions

from .conftest import BENQ, DELL, LAPTOP


@pytest.fixture
def state():
    return {"gaze": None, "pressed": False}


@pytest.fixture
def metrics(screens, clock, state):
    return SessionMetrics(screens, clock, lambda: state["gaze"], lambda: state["pressed"])


def test_wrong_jump_when_user_moves_back(metrics, clock):
    metrics.on_move((100, 100))
    metrics.record_warp(DELL, DELL.centre)
    clock.advance(1.0)
    metrics.on_move((100, 100))
    s = metrics.summary()
    assert (s["jumps"], s["wrong_jumps"], s["missed_jumps"]) == (1, 1, 0)


def test_confirmed_jump_then_leaving_is_not_wrong(metrics, clock, state):
    metrics.record_warp(DELL, DELL.centre)
    clock.advance(1.0)
    state["gaze"] = DELL.id
    metrics.on_click(DELL.centre, True)
    clock.advance(0.5)
    metrics.on_move((100, 100))
    s = metrics.summary()
    assert (s["confirmed_jumps"], s["wrong_jumps"], s["missed_jumps"]) == (1, 0, 1)


def test_late_move_after_jump_is_missed_not_wrong(metrics, clock):
    metrics.record_warp(DELL, DELL.centre)
    clock.advance(5.0)
    metrics.on_move((100, 100))
    assert metrics.summary()["missed_jumps"] == 1


def test_stale_move_right_after_warp_ignored(metrics, clock):
    metrics.on_move((100, 100))
    metrics.record_warp(DELL, DELL.centre)
    clock.advance(0.05)
    metrics.on_move((110, 100))
    s = metrics.summary()
    assert (s["wrong_jumps"], s["missed_jumps"]) == (0, 0)


def test_manual_crossing_counts_missed(metrics, clock):
    metrics.on_move((100, 100))
    metrics.on_move((100, 120))
    metrics.on_move((2000, 100))
    assert metrics.summary()["missed_jumps"] == 1


def test_drag_crossing_ignored(metrics, state):
    metrics.on_move((100, 100))
    state["pressed"] = True
    metrics.on_move((2000, 100))
    assert metrics.summary()["missed_jumps"] == 0


def test_click_agreement(metrics, state):
    state["gaze"] = LAPTOP.id
    metrics.on_click((100, 100), True)
    metrics.on_click((100, 100), False)
    metrics.on_click((2000, 100), True)
    state["gaze"] = None
    metrics.on_click((2000, 100), True)
    s = metrics.summary()
    assert (s["clicks"], s["clicks_agree"], s["clicks_disagree"], s["clicks_no_gaze"]) == (3, 1, 1, 1)
    assert s["screens"]["Built-in"] == {"clicks": 1, "agree": 1}
    assert s["screens"]["BenQ"] == {"clicks": 2, "agree": 0}


def test_report_text(metrics, clock, state):
    metrics.on_move((100, 100))
    metrics.record_warp(BENQ, BENQ.centre)
    clock.advance(1)
    state["gaze"] = BENQ.id
    metrics.on_click(BENQ.centre, True)
    clock.advance(600)
    text = format_report(metrics.summary(), "this session")
    assert "this session (10 min)" in text
    assert "Wrong-jump rate:   0%" in text and "1 confirmed by a click" in text
    assert "Gaze at clicks:    100%" in text
    assert "Accessibility" not in text


def test_report_handles_no_data_and_no_mouse(metrics, clock):
    clock.advance(4000)
    text = format_report(metrics.summary(), "x")
    assert "(1 h 6 min)" in text and "Wrong-jump rate:   -" in text
    assert "Accessibility" in text


def test_sessions_roundtrip_and_combine(tmp_path, metrics, state):
    path = tmp_path / "sessions.jsonl"
    assert load_sessions(path) == []
    state["gaze"] = LAPTOP.id
    metrics.on_click((100, 100), True)
    append_session(path, metrics.summary())
    append_session(path, metrics.summary())
    sessions = load_sessions(path)
    total = combine(sessions)
    assert len(sessions) == 2 and total["clicks"] == 2
    assert total["screens"]["Built-in"] == {"clicks": 2, "agree": 2}


def test_suspended_ignores_events_and_forgets_cursor(metrics, state):
    metrics.on_move((100, 100))
    with metrics.suspended():
        metrics.on_move((2000, 100))
        metrics.on_click((2000, 100), True)
    metrics.on_move((4500, 100))
    s = metrics.summary()
    assert (s["clicks"], s["missed_jumps"], s["moves"]) == (0, 0, 2)
