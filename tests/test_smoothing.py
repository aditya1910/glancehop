from glancehop.smoothing import GazeSmoother as _Smoother
from glancehop.smoothing import JumpFilter

FRAME = 1 / 15


def GazeSmoother(**kw):
    return _Smoother(**{"window": 0.2, "dwell": 0.3, **kw})


def feed(smoother, labels, start=0.0):
    t, out = start, None
    for label in labels:
        out = smoother.update(t, label)
        t += FRAME
    return out, t


def test_needs_dwell_before_switch():
    s = GazeSmoother()
    assert feed(s, [1] * 4)[0] is None
    assert feed(s, [1] * 10)[0] == 1


def test_brief_glance_does_not_switch():
    s = GazeSmoother()
    _, t = feed(s, [1] * 15)
    out, t = feed(s, [2] * 3, t)
    assert out == 1
    out, _ = feed(s, [1] * 3, t)
    assert s.stable == 1


def test_sustained_switch():
    s = GazeSmoother()
    _, t = feed(s, [1] * 15)
    out, _ = feed(s, [2] * 12, t)
    assert out == 2


def test_noise_below_share_keeps_screen():
    s = GazeSmoother()
    _, t = feed(s, [1] * 15)
    out, _ = feed(s, [2, 3] * 10, t)
    assert out == 1


def test_no_face_goes_stale():
    s = GazeSmoother(stale_after=1.0)
    _, t = feed(s, [1] * 15)
    out, t = feed(s, [None] * 5, t)
    assert out == 1
    out, _ = feed(s, [None] * 20, t)
    assert out is None


def test_never_seen_face():
    assert GazeSmoother().update(0.0, None) is None


def test_reset_clears_gaze():
    s = GazeSmoother()
    _, t = feed(s, [1] * 15)
    s.reset()
    assert s.stable is None
    assert s.update(t, None) is None


def test_jump_filter():
    f = JumpFilter(max_speed=400)
    assert f.accept(0.0, [0, 0, 0.5, 0.5])
    assert f.accept(1 / 30, [5, 0, 0.5, 0.5])
    assert not f.accept(2 / 30, [30, 10, 0.5, 0.5])
    assert f.accept(3 / 30, [31, 10, 0.5, 0.5])
    assert f.accept(3 / 30, [80, 10, 0.5, 0.5])


def test_jump_filter_single_glitch_loses_one_frame():
    f = JumpFilter(max_speed=400)
    results = [f.accept(i / 30, [y, 0]) for i, y in enumerate([0, 1, 40, 2, 3])]
    assert results == [True, True, False, True, True]


def test_dwell_override_waits_longer():
    s = GazeSmoother(window=0.2, dwell=0.1)
    out, _ = feed(s, [1] * 4)
    assert out == 1
    s2 = GazeSmoother(window=0.2, dwell=0.1)
    t = 0.0
    for _ in range(4):
        out = s2.update(t, 1, dwell=0.3)
        t += FRAME
    assert out is None
