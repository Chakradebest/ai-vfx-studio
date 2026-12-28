"""Small building blocks so every panel has the same spacing, labels and behavior."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QSize, Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from studio.app import sounds, theme


def label(text: str = "", role: str = "", wrap: bool = False, select: bool = False) -> QLabel:
    w = QLabel(text)
    w.setTextFormat(Qt.PlainText)
    if role:
        w.setProperty("role", role)
    if wrap:
        w.setWordWrap(True)
        w.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
    if select:
        w.setTextInteractionFlags(Qt.TextSelectableByMouse)
    return w


def set_role(w: QWidget, role: str) -> None:
    if w.property("role") != role:
        w.setProperty("role", role)
        w.style().unpolish(w)
        w.style().polish(w)


def button(text: str, fn: Callable, kind: str = "", icon: str = "", tip: str = "") -> QPushButton:
    b = QPushButton(f" {text}" if icon else text)
    b.pressed.connect(lambda: None if b.property("quietly") else sounds.play("press"))
    b.setAccessibleName(text)
    if kind:
        b.setProperty("kind", kind)
    if icon:
        theme.set_icon(b, icon, "on_ink" if kind == "primary" else "bad" if kind == "danger" else "text2")
        b.setIconSize(QSize(16, 16))
    if tip:
        b.setToolTip(tip)
    b.clicked.connect(lambda: fn())
    return b


def tool(icon: str, tip: str, fn: Callable | None = None, checkable: bool = False, size: int = 18) -> QToolButton:
    b = QToolButton()
    b.pressed.connect(lambda: None if b.property("quietly") else sounds.play("press"))
    theme.set_icon(b, icon, "text2", "text" if checkable else None)
    b.setIconSize(QSize(size, size))
    b.setToolTip(tip)
    b.setAccessibleName(tip.split("  ")[0])
    b.setCheckable(checkable)
    if fn:
        (b.toggled if checkable else b.clicked).connect((lambda v: fn(v)) if checkable else (lambda: fn()))
    return b


def check(text: str, fn: Callable[[bool], None], value: bool = False, tip: str = "") -> QCheckBox:
    c = QCheckBox(text)
    c.setChecked(value)
    c.setToolTip(tip)
    c.toggled.connect(fn)
    c.clicked.connect(lambda on: sounds.play("on" if on else "off"))
    return c


class Combo(QComboBox):
    def __init__(self):
        super().__init__()
        # Long entries are cut off in the closed box instead of widening the whole panel.
        self.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.setMinimumContentsLength(6)

    def showPopup(self) -> None:
        sounds.play("open")
        super().showPopup()

    def wheelEvent(self, e) -> None:
        e.ignore()  # scrolling the panel must not change settings


def combo(items: list[tuple[str, str]], fn: Callable[[str], None], value: str | None = None) -> QComboBox:
    c = Combo()
    for key, text in items:
        c.addItem(text, key)
    if value is not None:
        c.setCurrentIndex(max(0, c.findData(value)))
    c.activated.connect(lambda _: fn(c.currentData()))
    return c


def number(value: float, lo: float, hi: float, fn: Callable[[float], None], suffix: str = "", decimals: int = 1, step: float = 1.0) -> QDoubleSpinBox:
    s = QDoubleSpinBox()
    s.setDecimals(decimals)
    s.setRange(lo, hi)
    s.setSingleStep(step)
    s.setSuffix(suffix)
    s.setValue(value)
    s.setKeyboardTracking(False)
    s.valueChanged.connect(fn)
    s.wheelEvent = lambda e: e.ignore()
    return s


def slider(lo: int, hi: int, value: int, fn: Callable[[int], None], done: Callable[[], None] | None = None, name: str = "") -> QSlider:
    s = QSlider(Qt.Horizontal)
    s.setRange(lo, hi)
    s.setValue(value)
    s.setAccessibleName(name)
    s.valueChanged.connect(fn)
    if done:
        s.sliderReleased.connect(done)
    s.wheelEvent = lambda e: e.ignore()
    return s


def row(*items, spacing: int = 8, stretch: int | None = None) -> QWidget:
    w = QWidget()
    h = QHBoxLayout(w)
    h.setContentsMargins(0, 0, 0, 0)
    h.setSpacing(spacing)
    for i, it in enumerate(items):
        if it is None:
            h.addStretch(1)
        elif isinstance(it, QWidget):
            h.addWidget(it, 1 if stretch == i else 0)
    return w


def field(name: str, w: QWidget, tip: str = "") -> QWidget:
    lb = label(name, "label")
    lb.setMinimumWidth(98)
    lb.setBuddy(w)
    if tip:
        lb.setToolTip(tip)
        w.setToolTip(tip)
    return row(lb, w, stretch=1)


class Section(QWidget):
    """A titled part of a panel that folds away. The panel remembers nothing; every start shows the useful parts open."""

    def __init__(self, title: str, opened: bool = True):
        super().__init__()
        o = QVBoxLayout(self)
        o.setContentsMargins(0, 0, 0, 0)
        o.setSpacing(0)
        self.head = QToolButton()
        self.head.setProperty("kind", "fold")
        self.head.setCheckable(True)
        self.head.setChecked(opened)
        self.head.setText(title)
        self.head.setAccessibleName(title)
        self.head.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.head.setIconSize(QSize(12, 12))
        self.head.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.head.setFixedHeight(26)
        self.head.toggled.connect(self._fold)
        o.addWidget(self.head)
        self.box = QWidget()
        self.v = QVBoxLayout(self.box)
        self.v.setContentsMargins(12, 9, 12, 12)
        self.v.setSpacing(6)
        o.addWidget(self.box)
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
        self._fold(opened)

    def _fold(self, on: bool) -> None:
        self.box.setVisible(on)
        theme.set_icon(self.head, "chevron-down" if on else "chevron-right")


class Panel(QScrollArea):
    """Scrolling column. After ``section`` everything that is added belongs to that section."""

    def __init__(self, page: bool = False):
        super().__init__()
        self.page = page  # pages have plain headings, inspectors have folding sections
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setFrameShape(QFrame.NoFrame)
        self.body = QWidget()
        self.v = QVBoxLayout(self.body)
        self.v.setContentsMargins(0, 0, 0, 0)
        self.v.setSpacing(8 if page else 0)
        self.v.setAlignment(Qt.AlignTop)
        self.setWidget(self.body)
        self.at = self.v
        if not page:
            top = QWidget()
            self.at = QVBoxLayout(top)
            self.at.setContentsMargins(12, 12, 12, 12)
            self.at.setSpacing(6)
            self.v.addWidget(top)
            self._top = top

    def add(self, *ws) -> None:
        for w in ws:
            self.at.addWidget(w)

    def section(self, text: str, opened: bool = True) -> QWidget:
        if self.page:
            self.v.addSpacing(14 if self.v.count() else 0)
            lb = label(text, "section")
            self.v.addWidget(lb)
            return lb
        if self.at.parentWidget() is self._top and self.at.count() == 0:
            self._top.hide()
        s = Section(text, opened)
        self.v.addWidget(s)
        self.at = s.v
        return s


def area(kind: str) -> QFrame:
    """A plain colored part of the window: top, bottom, side, page, strip, low, notice or card."""
    f = QFrame()
    f.setProperty("area", kind)
    return f


def clear(layout) -> None:
    while layout.count():
        it = layout.takeAt(0)
        if it.widget():
            it.widget().hide()  # deletion waits for the event loop
            it.widget().deleteLater()


def seconds(s: float) -> str:
    s = int(round(s))
    return f"{s} s" if s < 60 else f"{s // 60} min {s % 60:02d} s" if s < 3600 else f"{s // 3600} h {s % 3600 // 60:02d} min"
