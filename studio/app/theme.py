"""Design tokens and widget styling. Widgets use tokens; a raw color elsewhere is a defect.

Direction: a grading suite, not a dashboard. Surfaces are neutral gray so they do not shift how footage colors look.
Color always has one meaning: accent = selection and focus, good / warn / bad = solve state.
Glass is only used for controls that float over the footage.
"""

from __future__ import annotations

import functools
import json
from pathlib import Path

from PySide6.QtCore import QByteArray, Qt
from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPalette, QPixmap
from PySide6.QtSvg import QSvgRenderer

T = {
    "well": "#0E0E0F",        # behind footage and the 3D view
    "canvas": "#161617",      # window
    "surface": "#1D1D1F",     # panels
    "raised": "#28282B",      # inputs, menus
    "hover": "#323236",
    "pressed": "#3B3B40",
    "line": "#2C2C30",
    "control": "#6E6E76",     # input borders, 3:1 on surfaces
    "text": "#F2F2F4",
    "text2": "#BABAC1",
    "text3": "#9C9CA5",
    "ink": "#F2F2F4",         # primary button
    "on_ink": "#161617",
    "accent": "#82B1FF",
    "good": "#5CCB8B",
    "warn": "#E2B04A",
    "bad": "#FF8A80",
    "glass": "rgba(30,30,33,0.82)",
    "glass_line": "rgba(255,255,255,0.14)",
}

REDUCED_MOTION = False


def color(name: str, alpha: float = 1.0) -> QColor:
    c = QColor(T.get(name, name))
    c.setAlphaF(alpha)
    return c


def contrast(a: str, b: str) -> float:
    """WCAG contrast ratio of two opaque tokens or hex colors."""
    def lum(h):
        h = T.get(h, h).lstrip("#")
        v = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
        v = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in v]
        return 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2]
    x, y = sorted((lum(a), lum(b)), reverse=True)
    return (x + 0.05) / (y + 0.05)


@functools.cache
def _icons() -> dict:
    return json.loads((Path(__file__).parent / "icons.json").read_text())


@functools.cache
def pixmap(name: str, tone: str = "text2", size: int = 18, dpr: float = 2.0) -> QPixmap:
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="{T.get(tone, tone)}" '
           f'stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">{_icons()[name]}</svg>')
    pm = QPixmap(int(size * dpr), int(size * dpr))
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    QSvgRenderer(QByteArray(svg.encode())).render(p)
    p.end()
    pm.setDevicePixelRatio(dpr)
    return pm


def icon(name: str, tone: str = "text2", on: str | None = None) -> QIcon:
    i = QIcon(pixmap(name, tone))
    i.addPixmap(pixmap(name, "#5A5A62"), QIcon.Disabled)
    if on:
        i.addPixmap(pixmap(name, on), QIcon.Normal, QIcon.On)
    return i


def font(size: int = 13, weight: int = 400, tabular: bool = False) -> QFont:
    f = QFont()
    f.setFamilies(["Segoe UI Variable Text" if size < 20 else "Segoe UI Variable Display", "Segoe UI",
                   ".AppleSystemUIFont", "Inter", "Noto Sans", "Ubuntu", "DejaVu Sans"])
    f.setPixelSize(size)
    f.setWeight(QFont.Weight(weight))
    if tabular:
        f.setFeature(QFont.Tag("tnum"), 1)
    return f


def apply(app) -> None:
    app.setStyle("Fusion")
    app.setFont(font())
    p = QPalette()
    for role, c in ((QPalette.Window, "canvas"), (QPalette.WindowText, "text"), (QPalette.Base, "raised"), (QPalette.Text, "text"),
                    (QPalette.Button, "raised"), (QPalette.ButtonText, "text"), (QPalette.Highlight, "accent"),
                    (QPalette.HighlightedText, "on_ink"), (QPalette.ToolTipBase, "raised"), (QPalette.ToolTipText, "text"),
                    (QPalette.PlaceholderText, "text3"), (QPalette.AlternateBase, "surface")):
        p.setColor(role, color(c))
    app.setPalette(p)
    app.setStyleSheet(QSS)


QSS = """
* { outline: none; }
QWidget { color: %(text)s; }
QMainWindow, QDialog, #canvas { background: %(canvas)s; }
#panel { background: %(surface)s; border-left: 1px solid %(line)s; }
#rail { background: %(canvas)s; border-right: 1px solid %(line)s; }
#bar { background: %(canvas)s; border-top: 1px solid %(line)s; }
#head { background: %(canvas)s; border-bottom: 1px solid %(line)s; }
QScrollArea, QScrollArea > QWidget > QWidget { background: transparent; border: none; }
QLabel[role="title"] { font-size: 20px; font-weight: 600; }
QLabel[role="section"] { font-size: 14px; font-weight: 600; }
QLabel[role="hint"] { color: %(text3)s; font-size: 12px; }
QLabel[role="label"] { color: %(text2)s; }
QLabel[role="good"] { color: %(good)s; } QLabel[role="warn"] { color: %(warn)s; } QLabel[role="bad"] { color: %(bad)s; }
QToolTip { background: %(raised)s; color: %(text)s; border: 1px solid %(control)s; padding: 4px 6px; font-size: 12px; }

QPushButton { background: %(raised)s; border: 1px solid transparent; border-radius: 6px; padding: 0 12px; min-height: 30px; font-weight: 500; }
QPushButton:hover { background: %(hover)s; } QPushButton:pressed { background: %(pressed)s; }
QPushButton:focus { border-color: %(accent)s; }
QPushButton:disabled { color: #74747C; background: #232326; }
QPushButton[kind="primary"] { background: %(ink)s; color: %(on_ink)s; font-weight: 600; min-height: 34px; }
QPushButton[kind="primary"]:hover { background: #FFFFFF; } QPushButton[kind="primary"]:pressed { background: #D5D5DA; }
QPushButton[kind="primary"]:focus { border: 2px solid %(accent)s; }
QPushButton[kind="primary"]:disabled { background: #38383C; color: #8C8C95; }
QPushButton[kind="quiet"] { background: transparent; } QPushButton[kind="quiet"]:hover { background: %(hover)s; }
QPushButton[kind="danger"] { color: %(bad)s; background: transparent; } QPushButton[kind="danger"]:hover { background: %(hover)s; }
QToolButton { background: transparent; border: 1px solid transparent; border-radius: 6px; padding: 5px; }
QToolButton:hover { background: %(hover)s; } QToolButton:pressed { background: %(pressed)s; }
QToolButton:checked { background: %(pressed)s; } QToolButton:focus { border-color: %(accent)s; }
#rail QToolButton { padding: 7px 2px 5px; font-size: 11px; color: %(text2)s; border-radius: 8px; }
#rail QToolButton:checked { background: %(raised)s; color: %(text)s; }
#rail QToolButton:disabled { color: #6C6C74; }

QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox { background: %(raised)s; border: 1px solid %(control)s; border-radius: 6px; padding: 0 8px; min-height: 28px; selection-background-color: %(accent)s; selection-color: %(on_ink)s; }
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus { border-color: %(accent)s; }
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled { color: #74747C; border-color: %(line)s; }
QSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::up-button, QDoubleSpinBox::down-button { width: 0; border: none; }
QComboBox::drop-down { border: none; width: 24px; }
QComboBox::down-arrow { image: url("%(chevron)s"); width: 14px; height: 14px; }
QComboBox QAbstractItemView { background: %(raised)s; border: 1px solid %(control)s; padding: 4px; selection-background-color: %(pressed)s; selection-color: %(text)s; }
QCheckBox { spacing: 8px; min-height: 26px; }
QCheckBox::indicator { width: 16px; height: 16px; border: 1px solid %(control)s; border-radius: 4px; background: %(raised)s; }
QCheckBox::indicator:checked { background: %(accent)s; border-color: %(accent)s; image: url("%(check)s"); }
QCheckBox::indicator:disabled { border-color: %(line)s; } QCheckBox:focus { color: %(accent)s; }
QSlider { min-height: 24px; }
QSlider::groove:horizontal { height: 4px; border-radius: 2px; background: %(pressed)s; }
QSlider::sub-page:horizontal { background: %(text3)s; border-radius: 2px; }
QSlider::handle:horizontal { width: 14px; height: 14px; margin: -5px 0; border-radius: 7px; background: %(ink)s; }
QSlider::handle:horizontal:focus { background: %(accent)s; }

QListWidget, QTableWidget, QPlainTextEdit { background: %(well)s; border: 1px solid %(line)s; border-radius: 8px; padding: 4px; }
QListWidget::item { border-radius: 6px; padding: 6px; } QListWidget::item:hover { background: %(hover)s; }
QListWidget::item:selected { background: %(pressed)s; color: %(text)s; }
QListWidget:focus, QTableWidget:focus { border-color: %(accent)s; }
QHeaderView::section { background: %(well)s; color: %(text3)s; border: none; padding: 4px 6px; font-size: 12px; }
QTableWidget { gridline-color: transparent; } QTableWidget::item:selected { background: %(pressed)s; color: %(text)s; }
QProgressBar { background: %(raised)s; border: none; border-radius: 3px; max-height: 6px; min-height: 6px; }
QProgressBar::chunk { background: %(accent)s; border-radius: 3px; }
QScrollBar:vertical { width: 10px; background: transparent; margin: 2px; }
QScrollBar::handle:vertical { background: %(pressed)s; border-radius: 3px; min-height: 30px; }
QScrollBar:horizontal { height: 10px; background: transparent; margin: 2px; }
QScrollBar::handle:horizontal { background: %(pressed)s; border-radius: 3px; min-width: 30px; }
QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0; } QScrollBar::add-page, QScrollBar::sub-page { background: none; }
QSplitter::handle { background: %(line)s; } QSplitter::handle:hover { background: %(control)s; }
QMenu { background: %(raised)s; border: 1px solid %(control)s; border-radius: 8px; padding: 4px; }
QMenu::item { padding: 6px 24px 6px 12px; border-radius: 5px; } QMenu::item:selected { background: %(pressed)s; }
QMenu::separator { height: 1px; background: %(line)s; margin: 4px 8px; }
QMenuBar { background: %(canvas)s; padding: 2px 6px; } QMenuBar::item { padding: 5px 9px; border-radius: 5px; background: transparent; color: %(text2)s; }
QMenuBar::item:selected { background: %(hover)s; color: %(text)s; }
#glass { background: %(glass)s; border: 1px solid %(glass_line)s; border-radius: 17px; }
#glass QToolButton { border-radius: 14px; } #glass QLabel { color: %(text)s; }
#notice { background: %(raised)s; border: 1px solid %(control)s; border-radius: 8px; }
#card { background: %(raised)s; border: 1px solid transparent; border-radius: 10px; }
#card:hover { background: %(hover)s; } #card:focus { border-color: %(accent)s; }
""" % {**T, "check": (Path(__file__).parent / "check.svg").as_posix(),
       "chevron": (Path(__file__).parent / "chevron.svg").as_posix()}
