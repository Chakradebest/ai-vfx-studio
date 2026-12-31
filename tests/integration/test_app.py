"""Drives the real window and the real worker process without a visible screen."""

import time

import cv2
import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QPushButton, QToolButton

from studio.compositing.matte import MaskFiles, mask_size
from studio.diagnostics.synthetic import object_mask
from studio.storage.project import Project
from tests.fixtures.clips import clip


@pytest.fixture(autouse=True)
def no_hidden_errors(monkeypatch):
    """Qt only prints errors that happen while it calls Python. Here they make the test fail."""
    import sys
    caught = []
    monkeypatch.setattr(sys, "excepthook", lambda t, v, tb: caught.append("".join(__import__("traceback").format_exception(t, v, tb))))
    yield
    assert not caught, caught[0]


@pytest.fixture(scope="module")
def win(tmp_path_factory):
    from studio.app import theme
    from studio.app.main import Window
    app = QApplication.instance() or QApplication([])
    theme.apply(app)
    w = Window()
    w.resize(1400, 860)
    w.show()
    w.folder = tmp_path_factory.mktemp("app")
    yield w
    w.st.worker.shutdown()
    w.st.project = None
    w.close()


def until(fn, timeout=60):
    t = time.time()
    while not fn():
        QApplication.processEvents()
        time.sleep(0.005)
        assert time.time() - t < timeout, "timed out"


def finish(w, timeout=240):
    until(lambda: not w.st.busy, timeout)


def mouse(v, kind, x, y, button=Qt.LeftButton):
    r = v._rect()
    p = QPointF(r.x() + x * r.width(), r.y() + y * r.height())
    e = QMouseEvent(kind, p, v.mapToGlobal(p), button, button if kind != QEvent.MouseButtonRelease else Qt.NoButton, Qt.NoModifier)
    {QEvent.MouseButtonPress: v.mousePressEvent, QEvent.MouseMove: v.mouseMoveEvent, QEvent.MouseButtonRelease: v.mouseReleaseEvent}[kind](e)


def drag(v, *pts):
    mouse(v, QEvent.MouseButtonPress, *pts[0])
    for p in pts[1:]:
        mouse(v, QEvent.MouseMove, *p)
    mouse(v, QEvent.MouseButtonRelease, *pts[-1])


def test_whole_session(win):
    w, st = win, win.st
    path, sc = clip("walk", 60)
    w.create(path, w.folder)
    finish(w)
    assert st.project.media["frame_count"] == 60 and w.space == "media"
    until(lambda: w.viewer.shown == 0)

    # scrubbing with keys
    w.setFocus()
    QTest.keyClick(w, Qt.Key_Right)
    QTest.keyClick(w, Qt.Key_Right, Qt.ShiftModifier)
    until(lambda: w.viewer.shown == 11)
    QTest.keyClick(w, Qt.Key_Space)
    until(lambda: st.frame > 16)
    w.stop()

    w.go("tracking")
    w.panels["tracking"].go.click()
    assert st.busy and w.bar.isVisible() and not w.panels["tracking"].go.isEnabled()
    finish(w)
    assert st.solve is not None, [h for h in st.history]
    assert "Good" in w.panels["tracking"].verdict.text()

    # select points, disable, undo
    until(lambda: w.viewer._proj is not None)
    drag(w.viewer, (0.2, 0.2), (0.4, 0.4), (0.6, 0.6))
    assert st.selected
    n = len(st.selected)
    w.panels["tracking"].disable.click()
    assert len(st.project.data["track_edits"]["disabled"]) == n
    st.undo()
    assert not st.project.data["track_edits"]["disabled"]

    # exclusion area
    st.set_tool("region")
    for p in ((0.1, 0.1), (0.3, 0.1), (0.3, 0.3)):
        mouse(w.viewer, QEvent.MouseButtonPress, *p)
    w.viewer._finish_region()
    assert len(st.project.data["exclude_regions"]) == 1
    st.undo()

    # 3D view
    w.go("scene")
    w.cloud.grab()
    m0 = st.alignment.copy()
    w.cloud.picks = [0, 1]
    w.panels["scene"].refresh()
    w.panels["scene"].dist.setValue(2.0)
    w.panels["scene"].b_scale.click()
    assert st.project.data["scene"]["metric"]
    a, b = w.cloud._xyz[:2]
    assert np.linalg.norm(a - b) == pytest.approx(2.0, abs=1e-6)
    st.undo()
    np.testing.assert_allclose(st.alignment, m0)

    # paint a mask, propagate, correct
    w.go("masking")
    st.set_frame(0)
    until(lambda: w.viewer.shown == 0)
    st.set_tool("brush")
    w.viewer.set_brush(60)
    drag(w.viewer, (0.3, 0.5), (0.5, 0.5))
    f = MaskFiles(st.project, st.layer_id)
    assert f.keys() == [0] and f.read(0)[mask_size(st.project.media)[1] // 2, int(0.4 * 960)] == 255
    st.undo()
    assert f.keys() == []
    gt = lambda n: cv2.resize(object_mask(sc, n, "wall"), mask_size(st.project.media), interpolation=cv2.INTER_NEAREST)  # noqa: E731
    st.commit_mask(0, gt(0))
    st.project.data["mask_engine"] = "classic"
    w.panels["masking"].prop.click()
    finish(w)
    assert len(f.frames()) == 60
    w.panels["masking"].expand.setValue(6)
    assert st.layer.expand == 6
    w.panels["masking"].expand.setValue(0)

    # export
    w.go("export")
    assert w.export.go.isEnabled()
    w.export.go.click()
    finish(w)
    assert "Exported 60 frames" in w.export.done.text()
    assert (w.export.target() / "scene.json").exists()

    # everything survives a restart
    root = st.project.root
    w.close_project()
    assert st.project is None and w.space == "home"
    w.open_project(root)
    assert st.solve is not None and st.project.layers()[0].keyframes == [0] and w.space == "tracking"


def test_cancel_from_the_window(win):
    w, st = win, win.st
    st.run("solve", {"fresh": True})
    until(lambda: st.progress and st.progress["stage"] == "Tracking features")
    st.cancel()
    finish(w, 20)
    assert st.history[0]["status"] == "cancelled"
    assert not w.bar.isVisible()


def test_errors_are_shown_with_a_next_step(win, tmp_path):
    w = win
    bad = tmp_path / "broken.mp4"
    bad.write_bytes(b"nope")
    w.create(bad, tmp_path)
    finish(w)
    assert any("broken.mp4" in t for t, _ in w.notices.items)
    w.notices.clear()
    assert not w.notices.items


def test_worker_crash_is_survived(win):
    w, st = win, win.st
    w.open_project(next(w.folder.glob("*.vfxproj")))
    st.run("solve", {"fresh": True})
    until(lambda: st.progress and st.progress["stage"] == "Tracking features")
    st.worker.proc.kill()
    finish(w, 15)
    assert st.history[0]["status"] == "error" and "stopped unexpectedly" in st.history[0]["message"]
    st.run("track")
    finish(w)
    assert st.history[0]["status"] == "result"


def test_missing_media_disables_processing(win, tmp_path):
    w, st = win, win.st
    src = tmp_path / "x.mp4"
    src.write_bytes(clip("walk", 60)[0].read_bytes())
    w.create(src, tmp_path)
    finish(w)
    root = st.project.root
    w.close_project()

    def gone():
        try:
            src.unlink()
        except PermissionError:
            return False
        return True
    until(gone, 5)  # closing a project must release its footage
    w.open_project(root)
    assert not st.media_ok() and "was not found" in w.stage.empty.text()
    assert w.panels["media"].relink.isVisibleTo(w.panels["media"]) and not w.panels["tracking"].go.isEnabled()


def test_appearance_changes_at_once_and_is_kept(win):
    from studio.app import look, theme
    from studio.app.appearance import Appearance
    d = Appearance(win)
    d.show()
    before = win.grab().toImage()
    d.swatches["sunset"].click()
    until(lambda: theme.T["accent"] == "#FF9F70")
    QApplication.processEvents()
    assert win.grab().toImage() != before and look.load().theme == "sunset"
    # The whole window changes, also while footage is shown.
    win.go("tracking")
    QApplication.processEvents()
    seen = set()
    for t in ("graphite", "gummy-bear", "treehouse", "deep-ocean", "blackout"):
        d.swatches[t].click()
        QApplication.processEvents()
        q = win.grab().toImage()
        seen.add((q.pixelColor(q.width() // 2, 4).name(), q.pixelColor(q.width() - 6, q.height() // 2).name()))
    assert len(seen) == 5
    for b in d.mode.group.buttons():
        b.click()
    for key in ("tracking", "scene", "masking", "depth", "export", "diagnostics", "home"):  # everything draws in the new look
        win.go(key)
        win.grab()
    for b in d.findChildren(QToolButton) + d.findChildren(QPushButton):
        assert b.accessibleName() or b.text()
    look.prefs = look.Prefs()
    d._apply()
    d.close()


def test_help_plays_the_tutorial_without_a_project(win):
    from studio.app.help import STEPS
    win.close_project()
    win.go("help")
    p = win.help.player
    assert not p.error and p.duration > 60 and win.space == "help"
    until(lambda: p.image is not None)
    p.play()
    until(lambda: p.at > 0.4)
    assert p.playing
    p.seek(p.duration / 2)
    until(lambda: abs(p.at - p.duration / 2) < 1.5 and p.at > p.duration / 2)
    p.seek(p.duration - 0.5)
    until(lambda: not p.playing)  # stops by itself at the end
    p.play()
    until(lambda: 0 < p.at < 2)  # and starts over
    win.go("home")
    assert not p.playing, "leaving the page stops it"
    assert all(s[2] in win.rail for s in STEPS) and not any(b.isEnabled() for b in win.help.need)
    win.open_project(next(win.folder.glob("*.vfxproj")))


def test_every_control_is_connected_and_named(win):
    for b in win.findChildren(QPushButton) + win.findChildren(QToolButton):
        if b.objectName().startswith("qt_"):
            continue
        assert b.receivers("2clicked(bool)") or b.receivers("2toggled(bool)") or b.receivers("2clicked()"), b.text() or b.toolTip()
        assert b.text().strip() or b.accessibleName(), "icon button without a name"


def test_projects_open_from_disk_with_no_window_state(win):
    assert Project.open(next(win.folder.glob("*.vfxproj"))).data["solves"]
