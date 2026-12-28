"""Current colors and widget styling. Widgets use tokens; a raw color elsewhere is a defect.

Color always has one meaning: accent = selection and focus, good / warn / bad = solve state. The footage itself always sits on
neutral dark gray (``stage``), whatever the theme, so the theme never changes how footage colors look.
"""

from __future__ import annotations

import functools
import json
from pathlib import Path

from PySide6.QtCore import QByteArray, QSize, Qt
from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPalette, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QApplication

from studio.app import look

C: dict[str, look.Rgb] = dict(look.roles("graphite", "dark"))
T: dict[str, str] = {k: look.hexed(v) for k, v in C.items()}
STAGE = {k: look.hexed(v) for k, v in look.roles("graphite", "dark").items()} | {"well": "#0E0E0F"}
generation = 0


def is_dark() -> bool:
    return look.luminance(C["surface"]) < 0.18


def color(name: str, alpha: float = 1.0) -> QColor:
    c = QColor(T.get(name, name))
    c.setAlphaF(alpha)
    return c


def stage(name: str, alpha: float = 1.0) -> QColor:
    """Colors for drawing on footage and in the 3D view."""
    c = QColor(STAGE[name])
    c.setAlphaF(alpha)
    return c


def contrast(a: str, b: str) -> float:
    """WCAG contrast ratio of two tokens or hex colors."""
    return look.contrast(look.parse(T.get(a, a)), look.parse(T.get(b, b)))


@functools.cache
def _icons() -> dict:
    return json.loads((Path(__file__).parent / "icons.json").read_text())


@functools.lru_cache(512)
def _pixmap(name: str, tone: str, size: int, dpr: float) -> QPixmap:
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="{tone}" '
           f'stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">{_icons()[name]}</svg>')
    pm = QPixmap(int(size * dpr), int(size * dpr))
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    QSvgRenderer(QByteArray(svg.encode())).render(p)
    p.end()
    pm.setDevicePixelRatio(dpr)
    return pm


def pixmap(name: str, tone: str = "text2", size: int = 18, dpr: float = 2.0) -> QPixmap:
    return _pixmap(name, T.get(tone, tone), size, dpr)


def icon(name: str, tone: str = "text2", on: str | None = None) -> QIcon:
    i = QIcon(pixmap(name, tone))
    i.addPixmap(pixmap(name, "disabled"), QIcon.Disabled)
    if on:
        i.addPixmap(pixmap(name, on), QIcon.Normal, QIcon.On)
    return i


def set_icon(w, name: str, tone: str = "text2", on: str | None = None) -> None:
    """Give a button an icon that follows the theme."""
    w._icon = (name, tone, on)
    w.setIcon(icon(name, tone, on))


def font(size: int = 13, weight: int = 400, tabular: bool = False) -> QFont:
    f = QFont()
    titles = look.find(look.prefs.theme).titles
    first = [titles] if titles and size >= 20 else []
    f.setFamilies([*first, "Segoe UI Variable Text" if size < 20 else "Segoe UI Variable Display", "Segoe UI",
                   ".AppleSystemUIFont", "Inter", "Noto Sans", "Ubuntu", "DejaVu Sans"])
    f.setPixelSize(size)
    f.setWeight(QFont.Weight(weight))
    if tabular:
        f.setFeature(QFont.Tag("tnum"), 1)
    return f


def _svg(name: str, tone: str) -> str:
    """Style sheets can only use picture files, so the few that follow the theme are written to the data folder."""
    from studio.storage.files import app_home
    folder = app_home() / "ui"
    folder.mkdir(exist_ok=True)
    f = folder / f"{name}-{tone.lstrip('#')}.svg"
    if not f.exists():
        source = (Path(__file__).parent / f"{name}.svg").read_text()
        f.write_text(source.replace("#161617", tone).replace("#BABAC1", tone))
    return f.as_posix()


def apply(app: QApplication, reload: bool = True) -> None:
    """Style the application. Called again whenever something in Appearance changes."""
    global generation
    if reload:
        look.prefs = look.load()
    generation += 1
    C.clear()
    C.update(look.roles(look.prefs.theme, look.prefs.mode))
    T.clear()
    T.update({k: look.hexed(v) for k, v in C.items()})
    app.setStyle("Fusion")
    app.setFont(font())
    p = QPalette()
    for role, c in ((QPalette.Window, "surface"), (QPalette.WindowText, "text"), (QPalette.Base, "raised"), (QPalette.Text, "text"),
                    (QPalette.Button, "raised"), (QPalette.ButtonText, "text"), (QPalette.Highlight, "accent"),
                    (QPalette.HighlightedText, "on_accent"), (QPalette.ToolTipBase, "raised"), (QPalette.ToolTipText, "text"),
                    (QPalette.PlaceholderText, "text3"), (QPalette.AlternateBase, "surface")):
        p.setColor(role, color(c))
    app.setPalette(p)
    app.setStyleSheet(_qss())
    for w in app.allWidgets():
        if spec := getattr(w, "_icon", None):
            w.setIcon(icon(*spec))
    for w in app.topLevelWidgets():
        if hasattr(w, "restyle"):
            w.restyle()


def _qss() -> str:
    t = look.find(look.prefs.theme)
    bar = C["canvas"]
    v = {**T, "bar": T["canvas"], "bar_line": look.hexed(look.mix(C["text"], bar, 0.13)), "bar_text": look.hexed(look.readable(C["text"], bar, 7)),
         "bar_text2": look.hexed(look.readable(C["text2"], bar, 4.6)), "bar_accent": look.hexed(look.readable(C["accent"], bar, 3.2)), "bar_hover": look.hexed(look.mix(C["text"], bar, 0.09)),
         "input": look.hexed(look.mix((0, 0, 0) if is_dark() else (255, 255, 255), C["surface"], 0.22 if is_dark() else 0.75)),
         "edge": look.hexed(look.mix(C["text"], C["surface"], 0.2)), "soft": look.hexed(look.mix(C["text"], C["surface"], 0.06)),
         "chosen": look.hexed(look.mix(C["accent"], C["surface"], 0.24)), "r": round(3 * min(t.corners, 1.4)),
         "title": f'font-family: "{t.titles}";' if t.titles else "", "check": _svg("check", T["on_accent"]), "chevron": _svg("chevron", T["text2"])}
    return QSS % v


QSS = """
* { outline: none; }
QWidget { color: %(text)s; }
QMainWindow, QDialog, QMessageBox { background: %(surface)s; }
QScrollArea, QScrollArea > QWidget > QWidget, QStackedWidget { background: transparent; border: none; }
QLabel { background: transparent; }
QLabel[role="title"] { font-size: 19px; font-weight: 600; %(title)s }
QLabel[role="section"] { font-weight: 600; }
QLabel[role="hint"] { color: %(text3)s; font-size: 12px; }
QLabel[role="label"] { color: %(text2)s; }
QLabel[role="good"] { color: %(good)s; font-weight: 600; } QLabel[role="warn"] { color: %(warn)s; font-weight: 600; } QLabel[role="bad"] { color: %(bad)s; font-weight: 600; }
QToolTip { background: %(raised)s; color: %(text)s; border: 1px solid %(control)s; padding: 4px 7px; font-size: 12px; }

QFrame[area="bar"] { background: %(bar)s; border: none; }
QFrame[area="top"] { background: %(bar)s; border: none; border-bottom: 1px solid %(bar_line)s; }
QFrame[area="bottom"] { background: %(bar)s; border: none; border-top: 1px solid %(bar_line)s; }
QFrame[area="side"] { background: %(surface)s; border: none; border-left: 1px solid %(bar_line)s; }
QFrame[area="page"] { background: %(surface)s; border: none; }
QFrame[area="strip"] { background: %(surface)s; border: none; border-bottom: 1px solid %(bar_line)s; }
QFrame[area="low"] { background: %(surface)s; border: none; border-top: 1px solid %(bar_line)s; }
QFrame[area="notice"] { background: %(raised)s; border: 1px solid %(control)s; border-left: 3px solid %(accent)s; }
QFrame[area="notice"][level="error"] { border-left-color: %(bad)s; } QFrame[area="notice"][level="warning"] { border-left-color: %(warn)s; }
QFrame[area="card"] { background: %(soft)s; border: 1px solid %(edge)s; border-radius: %(r)spx; }
QFrame[area="top"] QLabel, QFrame[area="bottom"] QLabel { color: %(bar_text2)s; font-size: 12px; }

QPushButton { background: %(raised)s; border: 1px solid %(edge)s; border-radius: %(r)spx; padding: 0 11px; min-height: 26px; }
QPushButton:hover { background: %(hover)s; border-color: %(control)s; } QPushButton:pressed { background: %(pressed)s; }
QPushButton:focus { border-color: %(accent)s; }
QPushButton:disabled { color: %(disabled)s; background: %(surface)s; border-color: %(line)s; }
QPushButton[kind="primary"] { background: %(ink)s; color: %(on_ink)s; border-color: %(ink)s; font-weight: 600; min-height: 30px; }
QPushButton[kind="primary"]:hover { background: %(ink_hover)s; } QPushButton[kind="primary"]:pressed { background: %(ink_pressed)s; }
QPushButton[kind="primary"]:focus { border: 1px solid %(text)s; }
QPushButton[kind="primary"]:disabled { background: %(soft)s; color: %(disabled)s; border-color: %(line)s; }
QPushButton[kind="quiet"] { background: transparent; border-color: transparent; color: %(text2)s; padding: 0 7px; } QPushButton[kind="quiet"]:hover { background: %(soft)s; color: %(text)s; }
QPushButton[kind="quiet"]:disabled { color: %(disabled)s; }
QPushButton[kind="quiet"]:focus { border-color: %(accent)s; }
QPushButton[kind="danger"] { color: %(bad)s; } QPushButton[kind="danger"]:disabled { color: %(disabled)s; }
QPushButton[kind="chip"] { min-height: 24px; padding: 0 10px; } QPushButton[kind="chip"]:checked { background: %(chosen)s; border-color: %(accent)s; }
QToolButton { background: transparent; border: 1px solid transparent; border-radius: %(r)spx; padding: 4px; }
QToolButton:hover { background: %(soft)s; } QToolButton:pressed { background: %(pressed)s; }
QToolButton:checked { background: %(chosen)s; border-color: %(accent)s; } QToolButton:focus { border-color: %(accent)s; }
QToolButton[kind="tab"] { color: %(bar_text2)s; border: none; border-radius: 0; padding: 0 13px; border-bottom: 2px solid transparent; border-top: 2px solid transparent; }
QToolButton[kind="tab"]:hover { color: %(bar_text)s; background: %(bar_hover)s; }
QToolButton[kind="tab"]:checked { color: %(bar_text)s; font-weight: 600; border-bottom-color: %(bar_accent)s; background: transparent; }
QToolButton[kind="tab"]:focus { background: %(bar_hover)s; }
QToolButton[kind="tab"]:disabled { color: %(disabled)s; }
QToolButton[kind="fold"] { font-weight: 600; text-align: left; border: none; border-radius: 0; padding: 0 6px; background: %(soft)s; }
QToolButton[kind="fold"]:hover { background: %(hover)s; } QToolButton[kind="fold"]:checked { background: %(soft)s; border: none; } QToolButton[kind="fold"]:focus { color: %(accent)s; }

QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox { background: %(input)s; border: 1px solid %(edge)s; border-radius: %(r)spx; padding: 0 7px; min-height: 24px; selection-background-color: %(accent)s; selection-color: %(on_accent)s; }
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus { border-color: %(accent)s; }
QComboBox:hover, QLineEdit:hover, QDoubleSpinBox:hover { border-color: %(control)s; }
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled { color: %(disabled)s; border-color: %(line)s; }
QSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::up-button, QDoubleSpinBox::down-button { width: 0; border: none; }
QComboBox::drop-down { border: none; width: 22px; }
QComboBox::down-arrow { image: url("%(chevron)s"); width: 13px; height: 13px; }
QComboBox QAbstractItemView { background: %(raised)s; border: 1px solid %(control)s; padding: 2px; selection-background-color: %(chosen)s; selection-color: %(text)s; }
QCheckBox { spacing: 8px; min-height: 22px; }
QCheckBox::indicator { width: 14px; height: 14px; border: 1px solid %(control)s; border-radius: 2px; background: %(input)s; }
QCheckBox::indicator:checked { background: %(accent)s; border-color: %(accent)s; image: url("%(check)s"); }
QCheckBox::indicator:disabled { border-color: %(line)s; } QCheckBox:focus { color: %(accent)s; } QCheckBox:disabled { color: %(disabled)s; }
QSlider { min-height: 22px; }
QSlider::groove:horizontal { height: 3px; background: %(edge)s; }
QSlider::sub-page:horizontal { background: %(accent)s; }
QSlider::handle:horizontal { width: 9px; height: 15px; margin: -6px 0; border-radius: 2px; background: %(text2)s; border: 1px solid %(surface)s; }
QSlider::handle:horizontal:hover, QSlider::handle:horizontal:pressed { background: %(text)s; } QSlider::handle:horizontal:focus { background: %(accent)s; }

QListWidget, QTreeWidget, QTableWidget, QPlainTextEdit { background: %(input)s; border: 1px solid %(edge)s; border-radius: %(r)spx; padding: 0; }
QListWidget::item, QTreeWidget::item { padding: 4px 6px; } QListWidget::item:hover, QTreeWidget::item:hover { background: %(soft)s; }
QListWidget::item:selected, QTreeWidget::item:selected, QTableWidget::item:selected { background: %(chosen)s; color: %(text)s; }
QListWidget::indicator, QTreeWidget::indicator { width: 13px; height: 13px; border: 1px solid %(control)s; border-radius: 2px; background: %(surface)s; }
QListWidget::indicator:checked, QTreeWidget::indicator:checked { background: %(accent)s; border-color: %(accent)s; image: url("%(check)s"); }
QListWidget:focus, QTreeWidget:focus, QTableWidget:focus { border-color: %(accent)s; }
QHeaderView { background: transparent; } QTableCornerButton::section { background: transparent; border: none; }
QHeaderView::section { background: %(soft)s; color: %(text2)s; border: none; border-bottom: 1px solid %(edge)s; padding: 4px 6px; font-size: 12px; }
QTableWidget { gridline-color: transparent; }
QProgressBar { background: %(bar_line)s; border: none; max-height: 4px; min-height: 4px; }
QProgressBar::chunk { background: %(bar_accent)s; }
QScrollBar:vertical { width: 10px; background: transparent; } QScrollBar:horizontal { height: 10px; background: transparent; }
QScrollBar::handle { background: %(edge)s; } QScrollBar::handle:vertical { min-height: 30px; margin: 0 2px; } QScrollBar::handle:horizontal { min-width: 30px; margin: 2px 0; } QScrollBar::handle:hover { background: %(control)s; }
QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0; } QScrollBar::add-page, QScrollBar::sub-page { background: none; }
QSplitter::handle { background: %(bar_line)s; }
QMenu { background: %(raised)s; border: 1px solid %(control)s; padding: 3px 0; }
QMenu::item { padding: 5px 26px 5px 14px; } QMenu::item:selected { background: %(chosen)s; } QMenu::item:disabled { color: %(disabled)s; }
QMenu::separator { height: 1px; background: %(line)s; margin: 3px 0; }
QMenuBar { background: transparent; padding: 0; } QMenuBar::item { padding: 8px 9px 7px; background: transparent; color: %(bar_text)s; }
QMenuBar::item:selected { background: %(bar_hover)s; }
"""

ICON = QSize(18, 18)
