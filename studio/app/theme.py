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

C: dict[str, look.Rgb] = dict(look.roles("fjord", "dark"))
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


def backdrop_of(w):
    return getattr(w.window(), "backdrop", None)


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
    corners = look.find(look.prefs.theme).corners
    glassy = look.prefs.surface == "glass"
    ink = "255,255,255" if is_dark() else "16,20,30"
    r, g, b = C["ink"]

    def rgba(a: float) -> str:
        return f"rgba({ink},{a})"
    if glassy:  # drops of glass: brighter at the top, with a bright upper and a faint lower edge
        hi, lo = (0.17, 0.07) if is_dark() else (0.95, 0.62)
        drop = f"qlineargradient(x1:0,y1:0,x2:0,y2:1,stop:0 rgba(255,255,255,{hi}),stop:1 rgba(255,255,255,{lo}))"
        over = f"qlineargradient(x1:0,y1:0,x2:0,y2:1,stop:0 rgba(255,255,255,{min(1, hi + 0.07)}),stop:1 rgba(255,255,255,{min(1, lo + 0.06)}))"
        edge = "rgba(255,255,255,0.16)" if is_dark() else "rgba(16,20,30,0.14)"
        main = f"qlineargradient(x1:0,y1:0,x2:0,y2:1,stop:0 {T['ink_hover']},stop:0.5 {T['ink']},stop:1 rgb({r},{g},{b}))"
    else:
        drop, over, edge, main = T["raised"], T["hover"], T["line"], T["ink"]
    v = {**T, "drop": drop, "over": over, "edge": edge, "main": main, "thin": rgba(0.07), "thin2": rgba(0.13), "input": rgba(0.06),
         "r_b": round(10 * corners), "r_i": round(8 * corners), "r_l": round(12 * corners), "r_m": round(12 * corners), "r_s": round(5 * min(corners, 1.2)),
         "title": f'font-family: "{t}";' if (t := look.find(look.prefs.theme).titles) else "",
         "check": _svg("check", T["on_accent"]), "chevron": _svg("chevron", T["text2"])}
    return QSS % v


QSS = """
* { outline: none; }
QWidget { color: %(text)s; }
QMainWindow { background: %(canvas)s; }
QDialog, QMessageBox { background: %(surface)s; }
QScrollArea, QScrollArea > QWidget > QWidget, QStackedWidget { background: transparent; border: none; }
QLabel { background: transparent; }
QLabel[role="title"] { font-size: 20px; font-weight: 600; %(title)s }
QLabel[role="section"] { font-size: 14px; font-weight: 600; }
QLabel[role="hint"] { color: %(text3)s; font-size: 12px; }
QLabel[role="label"] { color: %(text2)s; }
QLabel[role="good"] { color: %(good)s; } QLabel[role="warn"] { color: %(warn)s; } QLabel[role="bad"] { color: %(bad)s; }
QToolTip { background: %(raised)s; color: %(text)s; border: 1px solid %(control)s; padding: 5px 8px; font-size: 12px; }

QPushButton { background: %(drop)s; border: 1px solid %(edge)s; border-radius: %(r_b)spx; padding: 0 13px; min-height: 30px; font-weight: 500; }
QPushButton:hover { background: %(over)s; }
QPushButton:focus { border-color: %(accent)s; }
QPushButton:disabled { color: %(disabled)s; background: %(input)s; border-color: transparent; }
QPushButton[kind="primary"] { background: %(main)s; color: %(on_ink)s; font-weight: 600; min-height: 36px; border-radius: %(r_l)spx; border: 1px solid transparent; }
QPushButton[kind="primary"]:hover { background: %(ink_hover)s; } QPushButton[kind="primary"]:pressed { background: %(ink_pressed)s; }
QPushButton[kind="primary"]:focus { border: 2px solid %(accent)s; }
QPushButton[kind="primary"]:disabled { background: %(thin2)s; color: %(disabled)s; }
QPushButton[kind="quiet"] { background: transparent; border-color: transparent; } QPushButton[kind="quiet"]:hover { background: %(thin)s; }
QPushButton[kind="quiet"]:focus { border-color: %(accent)s; }
QPushButton[kind="danger"] { color: %(bad)s; background: transparent; border-color: transparent; } QPushButton[kind="danger"]:hover { background: %(thin)s; }
QPushButton[kind="chip"] { min-height: 28px; padding: 0 12px; } QPushButton[kind="chip"]:checked { background: %(thin2)s; border: 1px solid %(accent)s; font-weight: 600; }
QToolButton { background: transparent; border: 1px solid transparent; border-radius: %(r_b)spx; padding: 5px; }
QToolButton:hover { background: %(thin)s; } QToolButton:pressed { background: %(thin2)s; }
QToolButton:checked { background: %(thin2)s; } QToolButton:focus { border-color: %(accent)s; }
QToolButton[flows="true"] { font-size: 11px; color: %(text2)s; border-radius: 16px; padding: 5px 2px 4px; }
QToolButton[flows="true"]:checked, QToolButton[flows="true"]:pressed { background: transparent; color: %(text)s; }
QToolButton[flows="true"]:disabled { color: %(disabled)s; }

QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox { background: %(input)s; border: 1px solid %(control)s; border-radius: %(r_i)spx; padding: 0 9px; min-height: 28px; selection-background-color: %(accent)s; selection-color: %(on_accent)s; }
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus { border-color: %(accent)s; }
QComboBox:hover { background: %(thin2)s; }
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled { color: %(disabled)s; border-color: %(line)s; }
QSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::up-button, QDoubleSpinBox::down-button { width: 0; border: none; }
QComboBox::drop-down { border: none; width: 26px; }
QComboBox::down-arrow { image: url("%(chevron)s"); width: 14px; height: 14px; }
QComboBox QAbstractItemView { background: %(raised)s; border: 1px solid %(control)s; padding: 4px; selection-background-color: %(pressed)s; selection-color: %(text)s; }
QCheckBox { spacing: 9px; min-height: 26px; }
QCheckBox::indicator { width: 17px; height: 17px; border: 1px solid %(control)s; border-radius: %(r_s)spx; background: %(input)s; }
QCheckBox::indicator:checked { background: %(accent)s; border-color: %(accent)s; image: url("%(check)s"); }
QCheckBox::indicator:disabled { border-color: %(line)s; } QCheckBox:focus { color: %(accent)s; } QCheckBox:disabled { color: %(disabled)s; }
QSlider { min-height: 26px; }
QSlider::groove:horizontal { height: 6px; border-radius: 3px; background: %(thin2)s; }
QSlider::sub-page:horizontal { background: %(accent)s; border-radius: 3px; }
QSlider::handle:horizontal { width: 22px; height: 16px; margin: -6px 0; border-radius: 8px; background: %(text)s; border: 1px solid %(edge)s; }
QSlider::handle:horizontal:pressed { background: %(accent)s; } QSlider::handle:horizontal:focus { border: 2px solid %(accent)s; }

QListWidget, QTableWidget, QPlainTextEdit { background: %(input)s; border: 1px solid %(edge)s; border-radius: %(r_l)spx; padding: 4px; }
QListWidget::item { border-radius: %(r_i)spx; padding: 6px; } QListWidget::item:hover { background: %(thin)s; }
QListWidget::item:selected { background: %(thin2)s; color: %(text)s; }
QListWidget:focus, QTableWidget:focus { border-color: %(accent)s; }
QHeaderView { background: transparent; } QTableCornerButton::section { background: transparent; border: none; }
QHeaderView::section { background: transparent; color: %(text3)s; border: none; padding: 4px 6px; font-size: 12px; }
QTableWidget { gridline-color: transparent; } QTableWidget::item:selected { background: %(thin2)s; color: %(text)s; }
QProgressBar { background: %(thin2)s; border: none; border-radius: 3px; max-height: 6px; min-height: 6px; }
QProgressBar::chunk { background: %(accent)s; border-radius: 3px; }
QScrollBar:vertical { width: 10px; background: transparent; margin: 14px 2px; }
QScrollBar::handle:vertical { background: %(thin2)s; border-radius: 3px; min-height: 30px; } QScrollBar::handle:hover { background: %(control)s; }
QScrollBar:horizontal { height: 10px; background: transparent; margin: 2px 14px; }
QScrollBar::handle:horizontal { background: %(thin2)s; border-radius: 3px; min-width: 30px; }
QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0; } QScrollBar::add-page, QScrollBar::sub-page { background: none; }
QSplitter::handle { background: transparent; }
QMenu { background: %(raised)s; border: 1px solid %(control)s; border-radius: %(r_m)spx; padding: 5px; }
QMenu::item { padding: 7px 26px 7px 13px; border-radius: %(r_i)spx; } QMenu::item:selected { background: %(pressed)s; }
QMenu::separator { height: 1px; background: %(line)s; margin: 4px 8px; }
QMenuBar { background: transparent; padding: 0; } QMenuBar::item { padding: 5px 10px; border-radius: %(r_i)spx; background: transparent; color: %(text)s; }
QMenuBar::item:selected { background: %(thin2)s; }
"""

ICON = QSize(18, 18)
