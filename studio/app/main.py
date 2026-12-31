"""Main window and application entry point."""

from __future__ import annotations

import logging
import sys
import traceback
from logging.handlers import RotatingFileHandler
from pathlib import Path

from PySide6.QtCore import QSettings, Qt, QTimer
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMenuBar,
    QMessageBox,
    QProgressBar,
    QSizePolicy,
    QSplitter,
    QStackedWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from studio import __version__, edition
from studio.app import sounds, theme
from studio.app.appearance import Appearance, app_icon
from studio.app.cloud import CloudView
from studio.app.help import HelpPage
from studio.app.panels import (
    DepthPanel,
    DiagnosticsPage,
    ExportPage,
    HomePage,
    MaskPanel,
    MediaPanel,
    ScenePanel,
    Tools,
    TrackingPanel,
    ViewTools,
)
from studio.app.state import JOB_TITLES, Studio
from studio.app.timeline import Timeline
from studio.app.viewer import Viewer
from studio.app.widgets import area, label, seconds, set_role, tool
from studio.core.errors import StudioError
from studio.gpu.monitor import usage
from studio.media.probe import IMAGE_EXT, VIDEO_EXT
from studio.storage.files import app_home
from studio.storage.project import Project

NAME = edition.NAME
SPACES = [("home", "Home"), ("media", "Media"), ("tracking", "Tracking"), ("scene", "Scene"), ("masking", "Masking"), ("depth", "Depth"), ("export", "Export"),
          ("diagnostics", "System"), ("help", "Help")]
ALWAYS = ("home", "diagnostics", "help")  # these need no project


class Notices(QWidget):
    """Messages stay until dismissed, newest first, at most three."""

    def __init__(self, parent):
        super().__init__(parent)
        self.v = QVBoxLayout(self)
        self.v.setContentsMargins(0, 0, 0, 0)
        self.v.setSpacing(4)
        self.items: list[tuple[str, QWidget]] = []

    def push(self, level: str, text: str, hint: str) -> None:
        for t, w in list(self.items):
            if t == text or (level == "info" and w.property("level") == "info"):
                self._remove(w)
        w = area("notice")
        w.setProperty("level", level)
        h = QHBoxLayout(w)
        h.setContentsMargins(12, 10, 8, 10)
        pic = QLabel()
        pic.setPixmap(theme.pixmap(*{"error": ("circle-alert", "bad"), "warning": ("triangle-alert", "warn")}.get(level, ("info", "text2")), 18))
        pic.setAlignment(Qt.AlignTop)
        col = QVBoxLayout()
        col.setSpacing(2)
        a = label(text, wrap=True, select=True)
        a.setFont(theme.font(13, 600))
        col.addWidget(a)
        if hint:
            col.addWidget(label(hint, "label", wrap=True, select=True))
        h.addWidget(pic)
        h.addLayout(col, 1)
        x = tool("x", "Dismiss", lambda: self._remove(w), size=16)
        h.addWidget(x, 0, Qt.AlignTop)
        self.v.insertWidget(0, w)
        self.items.insert(0, (text, w))
        while len(self.items) > 3:
            self._remove(self.items[-1][1])
        if level == "info":
            QTimer.singleShot(8000, lambda: self._remove(w))
        self.place()

    def _remove(self, w: QWidget) -> None:
        if any(q is w for _, q in self.items):
            self.items = [i for i in self.items if i[1] is not w]
            self.v.removeWidget(w)
            w.hide()
            w.deleteLater()
            self.place()

    def clear(self) -> None:
        for _, w in list(self.items):
            self._remove(w)

    def place(self) -> None:
        width = min(460, self.parent().width() - 48)
        self.setVisible(bool(self.items))
        self.setFixedWidth(width)
        self.adjustSize()
        self.resize(width, self.v.totalHeightForWidth(width) if self.v.hasHeightForWidth() else self.sizeHint().height())
        self.move((self.parent().width() - width) // 2, 16)
        self.raise_()


class Stage(QWidget):
    """The picture or the 3D view, with its tools docked above."""

    def __init__(self, st: Studio):
        super().__init__()
        self.st = st
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        self.viewer, self.cloud = Viewer(st), CloudView(st)
        self.track_tools = Tools(st, [("none", "hand", "Move the view  V"), ("select", "mouse-pointer-2", "Select points  S"),
                                      ("add", "circle-dot", "Add a tracking point  A"), ("region", "pentagon", "Draw an area to ignore  R")])
        self.mask_tools = Tools(st, [("none", "hand", "Move the view  V"), ("click", "mouse-pointer-2", "Click an object  S"),
                                     ("box", "square-dashed", "Box around an object  B"), ("brush", "brush", "Paint  P"), ("erase", "eraser", "Erase  E")])
        self.view_tools = ViewTools(self.cloud)
        self.cloud.showChanged.connect(self._shown)
        self.cloud.modelLoaded.connect(self._dots)
        self.bar = area("strip")
        self.bar.setFixedHeight(34)
        h = QHBoxLayout(self.bar)
        h.setContentsMargins(6, 0, 10, 0)
        h.setSpacing(6)
        for t in (self.track_tools, self.mask_tools, self.view_tools):
            h.addWidget(t)
        self.note = label("", "hint")
        h.addWidget(self.note, 1)
        v.addWidget(self.bar)
        self.stack = QStackedWidget()
        self.stack.addWidget(self.viewer)
        self.stack.addWidget(self.cloud)
        v.addWidget(self.stack, 1)
        self.empty = QLabel("", self.stack)
        self.empty.setWordWrap(True)
        self.empty.setAlignment(Qt.AlignCenter)
        self.empty.setStyleSheet(f"color: {theme.STAGE['text2']}")
        st.toolChanged.connect(lambda _: self.describe())

    def show_for(self, space: str) -> None:
        self.track_tools.setVisible(space == "tracking")
        self.mask_tools.setVisible(space == "masking")
        self.view_tools.setVisible(space == "scene")
        self.space = space
        self._shown()
        self.describe()

    space = "media"

    def _shown(self) -> None:
        """The scene workspace shows the 3D view or, for the colored dots and for drawing, the footage."""
        if self.space == "scene":
            video = self.cloud.show_as == "footage"
            if video:
                self.viewer.set_mode("scene")
            elif self.st.tool in ("fix", "moves"):
                self.st.set_tool("none")
            self.stack.setCurrentWidget(self.viewer if video else self.cloud)
            self.describe()

    def _dots(self) -> None:
        self.viewer.dots, self.viewer.bodies = self.cloud.dots, self.cloud.bodies
        self.viewer.update()

    def describe(self) -> None:
        """What the mouse does now, in one line."""
        t = {"tracking": {"none": "Drag to move the picture", "select": "Drag around points to select them", "add": "Click a sharp corner to follow it",
                          "region": "Click around the area, double-click to close it"},
             "scene": {"fix": "Drag a box around what is wrong, then say what it is", "moves": "Drag a box around the thing that moves", "none": "Every dot has the color of what it lies on" if self.cloud.show_as == "footage" else ""},
             "masking": {"none": "Drag to move the picture", "click": "Click the object. Right-click a part that does not belong", "box": "Drag a box around the object",
                         "brush": "Paint over the object. [ and ] change the size", "erase": "Paint away what does not belong"}}.get(self.space, {}).get(self.st.tool, "")
        m = self.st.project.media if self.st.project else None
        self.note.setText(t or (f"{Path(m['path']).name}    {m['width']} × {m['height']}    {m['fps']:.4g} fps" if m and self.space in ("media", "depth") else ""))

    def resizeEvent(self, e) -> None:
        super().resizeEvent(e)
        self.empty.setGeometry(60, 0, max(10, self.stack.width() - 120), self.stack.height())


class Window(QMainWindow):
    def __init__(self):
        super().__init__()
        self.st = st = Studio()
        self.setWindowTitle(NAME)
        self.resize(1480, 900)
        self.setMinimumSize(1040, 640)
        self.setAcceptDrops(True)
        self.settings = QSettings(str(app_home() / "window.ini"), QSettings.IniFormat)
        self.space = "home"

        root = QWidget()
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        outer.addWidget(self._top())

        self.stage = Stage(st)
        self.viewer, self.cloud = self.stage.viewer, self.stage.cloud
        self.timeline = Timeline(st)
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        lv.setSpacing(0)
        lv.addWidget(self.stage, 1)
        self.transport = self._transport()
        low = area("low")
        bv = QVBoxLayout(low)
        bv.setContentsMargins(0, 0, 0, 0)
        bv.setSpacing(0)
        bv.addWidget(self.transport)
        bv.addWidget(self.timeline)
        lv.addWidget(low)

        self.inspect = QStackedWidget()
        side = area("side")
        side.setMinimumWidth(300)
        sv = QVBoxLayout(side)
        sv.setContentsMargins(1, 0, 0, 0)
        sv.addWidget(self.inspect)
        self.panels = {"media": MediaPanel(st, self), "tracking": TrackingPanel(st, self.viewer), "scene": ScenePanel(st, self.cloud, self, self.viewer),
                       "masking": MaskPanel(st, self.viewer, self.timeline), "depth": DepthPanel(st, self.viewer)}
        for p in self.panels.values():
            self.inspect.addWidget(p)
        self.split = QSplitter(Qt.Horizontal)
        self.split.addWidget(left)
        self.split.addWidget(side)
        self.split.setStretchFactor(0, 1)
        self.split.setCollapsible(0, False)
        self.split.setHandleWidth(1)
        self.split.setSizes([1140, 340])

        self.pages = QStackedWidget()
        self.home, self.export, self.diag = HomePage(st, self), ExportPage(st), DiagnosticsPage(st)
        self.help = HelpPage(st, self)
        self.sheets = {}
        for w in (self.home, self.split, self.export, self.diag, self.help):
            if w is not self.split:
                q = area("page")
                qv = QVBoxLayout(q)
                qv.setContentsMargins(0, 0, 0, 0)
                qv.addWidget(w)
                self.sheets[w], w = q, q
            self.pages.addWidget(w)
        outer.addWidget(self.pages, 1)
        outer.addWidget(self._status())
        self.notices = Notices(self.pages)

        self._menus()
        self.home.opened.connect(lambda p: self.open_project(Path(p)))
        st.notice.connect(self.notices.push)
        st.projectChanged.connect(self._project)
        st.mediaChanged.connect(self._empty)
        st.solveChanged.connect(self._empty)
        st.frameChanged.connect(self._frame)
        st.rangeChanged.connect(lambda: self._frame(st.frame))
        st.mediaChanged.connect(lambda: self._frame(st.frame))
        st.jobChanged.connect(self._job)
        st.jobFinished.connect(self._finished)
        self.play_timer = QTimer(self, timeout=self._play_step)
        self.play_timer.setTimerType(Qt.PreciseTimer)
        self.tick = QTimer(self, interval=1500, timeout=self._usage)
        self.tick.start()
        if self.settings.value("geometry"):
            self.restoreGeometry(self.settings.value("geometry"))
        if self.settings.value("split"):
            self.split.restoreState(self.settings.value("split"))
        self.go("home")
        self.home.refresh()
        self._project()

    # --- construction ------------------------------------------------------
    def _top(self) -> QWidget:
        """Menus, the pages in the order of the work, and what is always there."""
        w = area("top")
        w.setFixedHeight(36)
        h = QHBoxLayout(w)
        h.setContentsMargins(4, 0, 6, 0)
        h.setSpacing(0)
        if sys.platform == "darwin":
            self.bar_menu = self.menuBar()
        else:
            self.bar_menu = QMenuBar()
            self.bar_menu.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Expanding)
            h.addWidget(self.bar_menu)
            h.addSpacing(18)
        g = QButtonGroup(self)
        self.rail = {}
        for i, (key, text) in enumerate(SPACES):
            b = QToolButton()
            b.setProperty("kind", "tab")
            b.setText(text)
            b.setCheckable(True)
            b.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Expanding)
            b.setToolTip(f"{text}  Ctrl+{i + 1}")
            b.setAccessibleName(text)
            b.clicked.connect(lambda _=False, k=key: (sounds.play("flow"), self.go(k)))
            g.addButton(b)
            self.rail[key] = b
            if key == "diagnostics":
                h.addStretch(1)
            h.addWidget(b)
        b = QToolButton()
        b.setProperty("kind", "tab")
        b.setText("Preferences")
        b.setAccessibleName("Preferences")
        b.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Expanding)
        b.setToolTip("Color theme, app icon and sounds  Ctrl+,")
        b.clicked.connect(lambda: self.appearance())
        h.addWidget(b)
        return w

    def _transport(self) -> QWidget:
        w = QWidget()
        w.setFixedHeight(32)
        h = QHBoxLayout(w)
        h.setContentsMargins(12, 0, 12, 0)
        h.setSpacing(2)
        st = self.st
        self.timecode = label("", "label")
        self.timecode.setFont(theme.font(13, tabular=True))
        self.timecode.setMinimumWidth(210)
        self.b_play = tool("play", "Play  Space", self.toggle_play)
        h.addWidget(self.timecode)
        h.addStretch(1)
        for b in (tool("skip-back", "Start of the range  Home", lambda: st.set_frame(st.project.frame_range[0])),
                  tool("chevron-left", "Previous frame  Left", lambda: st.set_frame(st.frame - 1)), self.b_play,
                  tool("chevron-right", "Next frame  Right", lambda: st.set_frame(st.frame + 1)),
                  tool("skip-forward", "End of the range  End", lambda: st.set_frame(st.project.frame_range[1]))):
            h.addWidget(b)
        h.addStretch(1)
        self.framenote = label("", "hint")
        self.framenote.setMinimumWidth(180)
        self.framenote.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        h.addWidget(self.framenote)
        h.addWidget(tool("maximize", "Fit in view  F", self._fit))
        return w

    def _status(self) -> QWidget:
        w = area("bottom")
        w.setFixedHeight(26)
        h = QHBoxLayout(w)
        h.setContentsMargins(12, 0, 12, 0)
        h.setSpacing(10)
        self.job_label = label("Ready", "label")
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setFixedWidth(240)
        self.job_detail = label("", "hint")
        self.job_detail.setFont(theme.font(12, tabular=True))
        self.b_cancel = tool("x", "Cancel job  Esc", self.st.cancel, size=16)
        self.usage = label("", "hint")
        self.usage.setFont(theme.font(12, tabular=True))
        for x in (self.job_label, self.bar, self.job_detail, self.b_cancel):
            h.addWidget(x)
        h.addStretch(1)
        h.addWidget(self.usage)
        self.bar.hide()
        self.b_cancel.hide()
        return w

    def _menus(self) -> None:
        st = self.st

        def act(menu, text, fn, key=None):
            a = QAction(text, self)
            if key:
                a.setShortcut(QKeySequence(key))
            a.triggered.connect(lambda: fn())
            menu.addAction(a)
            return a

        f = self.bar_menu.addMenu("File")
        act(f, "New project from footage…", self.new_project, "Ctrl+N")
        act(f, "Open project…", self.open_dialog, "Ctrl+O")
        self.a_close = act(f, "Close project", lambda: self.close_project(), "Ctrl+W")
        f.addSeparator()
        act(f, "Quit", self.close, "Ctrl+Q")
        e = self.bar_menu.addMenu("Edit")
        act(e, "Undo", st.undo, "Ctrl+Z")
        act(e, "Redo", st.redo, "Ctrl+Shift+Z")
        v = self.bar_menu.addMenu("Page")
        for i, (key, text) in enumerate(SPACES[:-1]):
            act(v, text, lambda k=key: self.go(k), f"Ctrl+{i + 1}")
        v.addSeparator()
        act(v, "Preferences…", self.appearance, "Ctrl+,")
        h = self.bar_menu.addMenu("Help")
        act(h, "Tutorial and help", lambda: self.go("help"), "Ctrl+9")
        h.addSeparator()
        act(h, "Keyboard shortcuts", self._shortcuts, "F1")
        act(h, "About and licenses", self._about)

    def appearance(self) -> None:
        Appearance(self).open()

    def restyle(self) -> None:
        """Everything that was drawn with the old theme's colors is drawn again."""
        self.setWindowIcon(app_icon())
        QApplication.setWindowIcon(app_icon())
        _title_bar(self)
        if self.st.project:
            for p in self.panels.values():
                if hasattr(p, "refresh"):
                    p.refresh()
            self.export.refresh()
        self.home.refresh()
        self.diag._models()
        for w in (self.viewer, self.cloud, self.timeline):
            w.update()

    # --- navigation --------------------------------------------------------
    def go(self, key: str) -> None:
        if key not in ALWAYS and not self.st.project:
            return
        self.space = key
        self.rail[key].setChecked(True)
        self.stop()
        if key in self.panels:
            self.pages.setCurrentWidget(self.split)
            self.inspect.setCurrentWidget(self.panels[key])
            self.stage.stack.setCurrentWidget(self.cloud if key == "scene" else self.viewer)
            if key != "scene":
                self.viewer.set_mode(key)
            self.timeline.set_lane({"masking": "masks"}.get(key, "solve"))
            self.st.set_tool({"tracking": "select", "masking": "click"}.get(key, "none"))
            self.stage.show_for(key)
        else:
            self.pages.setCurrentWidget(self.sheets[{"home": self.home, "export": self.export, "diagnostics": self.diag, "help": self.help}[key]])
            self.st.set_tool("none")
            if key == "diagnostics":
                self.diag.tick()
        self._empty()
        (self.pages.currentWidget() if key not in self.panels else self.stage.stack.currentWidget()).setFocus()

    def _empty(self) -> None:
        t = ""
        if self.st.project:
            if not self.st.project.media:
                t = "" if self.st.busy else "Import footage to begin."
            elif not self.st.media_ok():
                t = f"{Path(self.st.project.media['path']).name} was not found.\nUse Relink footage in Media to choose its new location."
            elif self.space == "scene" and self.st.solve is None:
                t = "The 3D scene appears here after the camera is solved.\nRun Track and solve in Tracking."
        self.stage.empty.setText(t)
        self.stage.empty.setVisible(bool(t))
        self.stage.empty.raise_()

    def _project(self) -> None:
        self._check_export()
        p = self.st.project
        self.setWindowTitle(f"{p.name} – {NAME}" if p else NAME)
        for k, b in self.rail.items():
            b.setEnabled(bool(p) or k in ALWAYS)
        self.a_close.setEnabled(bool(p))
        self._empty()

    # --- projects ----------------------------------------------------------
    def _check_export(self) -> None:
        """An export keeps the masks of the version that made it. Blender would go on showing the old ones."""
        from studio.schemas.exchange import MANIFEST_NAME
        from studio.storage.files import read_json
        p = self.st.project
        try:
            man = read_json(Path(p.data["export"].get("target") or p.path("exports", "blender")) / MANIFEST_NAME) if p else None
            old = man and tuple(int(x) for x in str(man["generator"]["version"]).split(".")[:2]) < tuple(int(x) for x in __version__.split(".")[:2])
        except (OSError, ValueError, KeyError, TypeError):
            return
        if old:
            self.st.notice.emit("warning", "The Blender export of this project was made by an older version.", "Press Export once more, then Update imported assets in Blender. Masks, light and moving things need it.")

    def _filter(self) -> str:
        return "Video and images (" + " ".join(f"*{e}" for e in sorted(VIDEO_EXT | IMAGE_EXT)) + ");;All files (*)"

    def new_project(self, path: str | None = None) -> None:
        if self._blocked():
            return
        if not path:
            path, _ = QFileDialog.getOpenFileName(self, "Choose footage", self.settings.value("media_dir", str(Path.home() / "Videos")), self._filter())
        if not path:
            return
        src = Path(path)
        folder = QFileDialog.getExistingDirectory(self, "Where should the project be stored?", self.settings.value("project_dir", str(Path.home() / "Documents")))
        if folder:
            self.settings.setValue("media_dir", str(src.parent))
            self.settings.setValue("project_dir", folder)
            self.create(src, Path(folder))

    def create(self, src: Path, folder: Path) -> None:
        base = src.name if src.is_dir() else src.stem
        name, n = base, 2
        while (folder / f"{name}.vfxproj").exists():
            name, n = f"{base} {n}", n + 1
        try:
            p = Project.create(folder, name)
        except (StudioError, OSError) as e:
            self.st.notice.emit("error", getattr(e, "message", "The project could not be created."), getattr(e, "hint", str(e)))
            return
        self.st.set_project(p)
        self.go("media")
        self._import(src)

    def _import(self, src: Path) -> None:
        fps = 24.0
        if src.is_dir() or src.suffix.lower() in IMAGE_EXT:
            from PySide6.QtWidgets import QInputDialog
            fps, ok = QInputDialog.getDouble(self, "Image sequence", "Frames per second", 24.0, 1, 1000, 3)
            if not ok:
                return
        self.st.run("import_media", {"path": str(src), "sequence_fps": fps})

    def import_dialog(self) -> None:
        if self._blocked():
            return
        if self.st.project.media and QMessageBox.question(
                self, "Replace footage", "The solves and depth of this project belong to the current footage and will be detached. Continue?") != QMessageBox.Yes:
            return
        path, _ = QFileDialog.getOpenFileName(self, "Choose footage", self.settings.value("media_dir", ""), self._filter())
        if path:
            self._import(Path(path))

    def open_dialog(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Open a project folder (.vfxproj)", self.settings.value("project_dir", str(Path.home() / "Documents")))
        if d:
            self.open_project(Path(d))

    def open_project(self, path: Path) -> None:
        if self._blocked():
            return
        try:
            p = Project.open(path)
        except StudioError as e:
            self.st.notice.emit("error", e.message, e.hint)
            return
        self.notices.clear()
        self.st.set_project(p)
        self.go("tracking" if p.data["active_solve"] else "media")

    def close_project(self) -> None:
        if not self._blocked():
            self.st.save()
            self.st.set_project(None)
            self.go("home")

    def relink(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Find the footage", "", self._filter())
        if path:
            same = self.st.project.relink(Path(path))
            self.st.mediaChanged.emit()
            if not same:
                self.st.notice.emit("warning", "This is a different file from the one that was imported.",
                                    "Existing solves may not match. Use Replace footage if you want to start over with it.")

    def _blocked(self) -> bool:
        if self.st.busy:
            self.st.notice.emit("warning", "A job is still running.", "Wait for it to finish or cancel it first.")
        return self.st.busy

    # --- playback ----------------------------------------------------------
    def toggle_play(self) -> None:
        if self.play_timer.isActive():
            self.stop()
        elif self.st.frame_count:
            fps = self.st.project.media["fps"]
            self._skip = max(1, round(fps / 60))  # the screen shows at most about 60 frames per second
            self.play_timer.start(int(1000 * self._skip / fps))
            theme.set_icon(self.b_play, "pause")

    def stop(self) -> None:
        self.play_timer.stop()
        theme.set_icon(self.b_play, "play")

    def _play_step(self) -> None:
        if self.viewer.isVisible() and self.viewer.shown != self.st.frame:
            return  # wait for the decoder instead of dropping out of sync
        a, b = self.st.project.frame_range
        n = self.st.frame + self._skip
        self.st.set_frame(a if n > b or n < a else n)

    def _fit(self) -> None:
        (self.cloud.frame_all if self.space == "scene" else self.viewer.fit)()

    def _frame(self, n: int) -> None:
        if self.st.pts is None or not self.st.project:
            self.timecode.setText("")
            self.framenote.setText("")
            return
        t = float(self.st.pts[n] - self.st.pts[0])
        self.timecode.setText(f"Frame {n}   {int(t // 60):02d}:{t % 60:06.3f}")
        s, note = self.st.solve, ""
        if s is not None and s.frames[0] <= n <= s.frames[-1]:
            i = s.index(n)
            note = ("Keyframe", "Solved", "Interpolated", "Not solved")[int(s.status[i])]
            if s.error[i] == s.error[i]:
                note += f", {s.error[i]:.2f} px"
        self.framenote.setText(note)

    # --- jobs --------------------------------------------------------------
    def _job(self, j: dict | None) -> None:
        on = j is not None
        self.bar.setVisible(on)
        self.b_cancel.setVisible(on)
        if not on:
            self.job_label.setText("Ready")
            self.job_detail.setText("")
            self._empty()
            return
        import time
        self.b_cancel.setEnabled(j["stage"] != "Stopping")
        self.job_label.setText(f"{JOB_TITLES[j['job']]}: {j['stage']}" if j["stage"] not in ("Starting", "Stopping") else f"{JOB_TITLES[j['job']]}: {j['stage'].lower()}")
        f = j["fraction"]
        self.bar.setRange(0, 0 if f is None else 1000)
        if f is not None:
            self.bar.setValue(int(1000 * f))
        self.job_detail.setText("   ".join(x for x in (f"{100 * f:.0f}%" if f is not None else "", j["message"], seconds(time.time() - j["started"])) if x))

    def _finished(self, job: str, e: dict) -> None:
        if e["type"] == "error":
            sounds.play("problem")
        if e["type"] != "result":
            return
        if e.get("elapsed", 0) > 3:
            sounds.play("done")
        if job in ("solve", "auto"):
            q = self.st.solve.meta["metrics"]["quality"]
            if q == "good" and self.space == "media":
                self.go("tracking")
        self.setWindowTitle(self.windowTitle())
        QApplication.alert(self)

    def _usage(self) -> None:
        if self.space == "diagnostics":
            self.diag.tick()
        if not self.isActiveWindow() and not self.st.busy:
            return
        u = usage()
        self.usage.setText((f"GPU {u['gpu']}%   VRAM {u['vram_used_gb']} of {u['vram_total_gb']} GB   " if u["gpu"] is not None else "") +
                           f"Memory {u['ram_used_gb']} of {u['ram_total_gb']} GB")

    # --- input -------------------------------------------------------------
    def keyPressEvent(self, e) -> None:
        k, st = e.key(), self.st
        if not st.project or self.pages.currentWidget() is not self.split:
            return super().keyPressEvent(e)
        step = 10 if e.modifiers() & Qt.ShiftModifier else 1
        tools = {"tracking": {Qt.Key_V: "none", Qt.Key_S: "select", Qt.Key_A: "add", Qt.Key_R: "region"},
                 "masking": {Qt.Key_V: "none", Qt.Key_S: "click", Qt.Key_B: "box", Qt.Key_P: "brush", Qt.Key_E: "erase"}}.get(self.space, {})
        a, b = st.project.frame_range
        if k in tools and not e.modifiers():
            st.set_tool(tools[k])
        elif k == Qt.Key_Space:
            self.toggle_play()
        elif k == Qt.Key_Left:
            st.set_frame(st.frame - step)
        elif k == Qt.Key_Right:
            st.set_frame(st.frame + step)
        elif k == Qt.Key_Home:
            st.set_frame(a)
        elif k == Qt.Key_End:
            st.set_frame(b)
        elif k == Qt.Key_I and st.frame_count:
            st.set_range(st.frame, max(b, st.frame))
        elif k == Qt.Key_O and st.frame_count:
            st.set_range(min(a, st.frame), st.frame)
        elif k == Qt.Key_F:
            self._fit()
        elif k == Qt.Key_Delete and self.space == "tracking":
            self.panels["tracking"]._disable(True)
        elif k == Qt.Key_K and self.space == "masking":
            self.panels["masking"]._approve()
        elif k in (Qt.Key_Return, Qt.Key_Enter) and self.space == "masking" and st.preview:
            self.panels["masking"]._accept()
        elif k in (Qt.Key_BracketLeft, Qt.Key_BracketRight) and self.space == "masking":
            self.panels["masking"].brush.setValue(int(self.viewer.brush * (0.85 if k == Qt.Key_BracketLeft else 1.2)) + (k == Qt.Key_BracketRight))
        elif k == Qt.Key_Escape and st.tool in ("fix", "moves"):
            st.set_tool("none")
        elif k == Qt.Key_Escape and st.busy:
            st.cancel()
        else:
            super().keyPressEvent(e)

    def dragEnterEvent(self, e) -> None:
        if e.mimeData().hasUrls() and self._dropped(e) is not None:
            e.acceptProposedAction()

    def _dropped(self, e) -> Path | None:
        p = Path(e.mimeData().urls()[0].toLocalFile())
        return p if p.is_dir() or p.suffix.lower() in VIDEO_EXT | IMAGE_EXT else None

    def dropEvent(self, e) -> None:
        p = self._dropped(e)
        if p.is_dir() and (p / "project.json").exists():
            self.open_project(p)
        elif self.st.project and not self.st.project.media:
            self._import(p)
        else:
            self.new_project(str(p))

    # --- help --------------------------------------------------------------
    def _shortcuts(self) -> None:
        QMessageBox.information(self, "Keyboard shortcuts",
                                "Space: play or pause\nLeft, Right: one frame, with Shift ten\nHome, End: ends of the range\nI, O: set range start and end\n"
                                "F: fit in view\nMouse wheel: zoom, middle button or Alt: move\n\nTracking\nS select, A add point, R draw area, V move, Delete disable points\n\n"
                                "Masking\nS click, B box, P paint, E erase, [ and ] brush size\nEnter use mask, K approve frame\nRight click removes from the mask\n\n"
                                "Ctrl+1 to Ctrl+9: workspaces\nCtrl+Z, Ctrl+Shift+Z: undo and redo")

    def _about(self) -> None:
        QMessageBox.information(self, "About", f"{NAME} {__version__}\nFree software under the GNU GPL, version 3 or later.\n\nAll processing happens on this computer.\n\nBuilt with COLMAP and Ceres (BSD), OpenCV (Apache-2.0), "
                                "ONNX Runtime (MIT), NVIDIA Warp (Apache-2.0), Qt for Python (LGPL-3.0), FFmpeg (GPL), OpenEXR (BSD), Lucide icons (ISC).\n"
                                "Models: EdgeTAM, SAM 2.1, Depth Anything V2 and 3 Small (Apache-2.0), UPerNet ConvNeXt (MIT).\n\nFull notices are in THIRD_PARTY_NOTICES.md.")

    def changeEvent(self, e) -> None:
        super().changeEvent(e)
        from PySide6.QtCore import QEvent
        if e.type() == QEvent.ActivationChange and self.isActiveWindow() and hasattr(self, "notices"):
            self.st.look_for_moves()

    def closeEvent(self, e) -> None:
        if self.st.project:
            self.st._claim(None)
        if self.st.busy and QMessageBox.question(self, "Quit", "A job is running. Finished frames are kept and it can continue later. Quit now?") != QMessageBox.Yes:
            e.ignore()
            return
        self.st.save()
        self.settings.setValue("geometry", self.saveGeometry())
        self.settings.setValue("split", self.split.saveState())
        self.tick.stop()
        self.play_timer.stop()
        self.st.worker.shutdown()
        self.viewer.shutdown()
        self.help.player.shutdown()
        e.accept()


def _title_bar(w) -> None:
    if sys.platform == "win32":
        import ctypes
        try:
            set_ = ctypes.windll.dwmapi.DwmSetWindowAttribute
            v = ctypes.c_int(int(theme.is_dark()))
            set_(int(w.winId()), 20, ctypes.byref(v), 4)
            r, g, b = theme.C["canvas"]
            v = ctypes.c_int(r | g << 8 | b << 16)  # Windows 11 paints the title bar in the window's own color
            set_(int(w.winId()), 35, ctypes.byref(v), 4)
        except (OSError, AttributeError):
            pass


def main() -> int:
    if "--worker" in sys.argv:
        from studio.jobs.worker import main as worker
        return worker()
    if "--job" in sys.argv:
        from studio.jobs.once import main as once
        return once(sys.argv)
    log = logging.getLogger("studio.app")
    h = RotatingFileHandler(app_home() / "app.log", maxBytes=1_000_000, backupCount=1, encoding="utf-8")
    h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(h)
    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(sys.argv[:1])
    app.setApplicationName(NAME)
    if sys.platform == "win32":  # its own taskbar button and icon instead of Python's
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Chakradebest.VFXStudio" + ("Light" if edition.LIGHT else ""))
    theme.apply(app)
    app.setWindowIcon(app_icon())
    w = Window()

    def hook(t, v, tb):
        text = "".join(traceback.format_exception(t, v, tb))
        log.error(text)
        sys.stderr.write(text)
        w.st.notice.emit("error", f"Something went wrong: {v}", f"Your project is safe. Details are in {app_home() / 'app.log'}.")
    sys.excepthook = hook
    w.show()
    _title_bar(w)
    from studio.export.blender import update_addon
    from studio.jobs.once import remember_program
    try:
        remember_program()
        if v := update_addon():
            w.st.notice.emit("info", f"The add-on in Blender was updated to {v}.", "If Blender is open, restart it.")
    except OSError as e:
        log.warning("%s", e)
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    if args and Path(args[0]).exists():
        p = Path(args[0])
        QTimer.singleShot(0, lambda: w.open_project(p) if (p / "project.json").exists() or p.name == "project.json" else w.new_project(str(p)))
    return app.exec()


__all__ = ["Window", "main", "set_role"]

if __name__ == "__main__":
    sys.exit(main())
