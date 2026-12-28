"""Preferences: color theme, app icon and sounds. Every change shows at once and is kept."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QRectF, QSize, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPen
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QDialog,
    QGridLayout,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from studio.app import look, sounds, theme
from studio.app.widgets import Panel, button, check, field, label, row, slider

ASSETS = Path(__file__).resolve().parents[2] / "assets"


def app_icon(id: str = "") -> QIcon:
    f = ASSETS / "icons" / f"{id or look.prefs.icon}.png"
    return QIcon(str(f if f.exists() else ASSETS / "icon.png"))


class Swatch(QToolButton):
    """A theme as a tiny window: its bar, its panel and its accent."""

    def __init__(self, t: look.Theme):
        super().__init__()
        self.t = t
        self.setCheckable(True)
        self.setFixedSize(104, 70)
        self.setToolTip(t.name + {"dark": ", dark only", "light": ", light only"}.get(t.always, ""))
        self.setAccessibleName(t.name)

    def paintEvent(self, _) -> None:
        p = QPainter(self)
        c = look.roles(self.t.id, look.prefs.mode)
        r = QRectF(3, 3, 98, 46)
        p.fillRect(r, QColor(*c["canvas"]))
        p.fillRect(QRectF(r.x(), r.y() + 9, 60, 37), QColor(look.hexed(look.mix((0, 0, 0), c["canvas"], 0.35))))
        p.fillRect(QRectF(r.x() + 60, r.y() + 9, 38, 37), QColor(*c["surface"]))
        for i, w in enumerate((10, 14, 11)):
            p.fillRect(QRectF(r.x() + 6 + i * 18, r.y() + 3.5, w, 2.5), QColor(*(c["accent"] if i == 1 else c["text3"])))
        p.fillRect(QRectF(r.x() + 65, r.y() + 14, 28, 7), QColor(*c["ink"]))
        for i in range(3):
            p.fillRect(QRectF(r.x() + 65, r.y() + 26 + i * 6, 22 - 5 * i, 2.5), QColor(*c["text2"]))
        on = self.isChecked()
        p.setPen(QPen(theme.color("accent" if on or self.hasFocus() else "edge" if "edge" in theme.T else "control"), 2 if on else 1))
        p.drawRect(r.adjusted(-1, -1, 1, 1))
        p.setPen(theme.color("text" if on else "text2"))
        p.setFont(theme.font(11, 600 if on else 400))
        p.drawText(QRectF(0, 52, 104, 17), Qt.AlignCenter, p.fontMetrics().elidedText(self.t.name, Qt.ElideRight, 100))


def chips(items: list[tuple[str, str]], value: str, fn) -> tuple[QWidget, QButtonGroup]:
    """A row of buttons of which one is chosen."""
    g = QButtonGroup()
    bs = []
    for i, (key, text) in enumerate(items):
        b = button(text, lambda: None, "chip")
        b.setCheckable(True)
        b.setChecked(key == value)
        b.setProperty("quietly", True)
        b.clicked.connect(lambda _=False, k=key, i=i: (sounds.play("select", i / max(1, len(items) - 1)), fn(k)))
        b.key = key
        g.addButton(b)
        bs.append(b)
    w = row(*bs, None, spacing=4)
    w.group = g
    return w, g


class Appearance(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Preferences")
        self.resize(740, 720)
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        self.p = p = Panel(page=True)
        v.addWidget(p)
        pr = look.prefs
        p.v.setContentsMargins(22, 18, 22, 20)
        p.section("Color theme")
        self.mode, _ = chips([("dark", "Dark"), ("light", "Light")], pr.mode, lambda k: self._set(mode=k))
        p.add(self.mode, label("Footage and the 3D view always stay on neutral dark gray, so a theme never changes how the colors of your shot look.", "hint", wrap=True))
        self.swatches: dict[str, Swatch] = {}
        self.group = QButtonGroup(self)
        for name in dict.fromkeys(t.group for t in look.THEMES):
            p.add(label(name, "label"))
            w = QWidget()
            g = QGridLayout(w)
            g.setContentsMargins(0, 0, 0, 0)
            g.setSpacing(6)
            g.setAlignment(Qt.AlignLeft)
            for i, t in enumerate(x for x in look.THEMES if x.group == name):
                s = Swatch(t)
                s.setChecked(t.id == pr.theme)
                s.clicked.connect(lambda _=False, k=t.id: self._set(theme=k))
                self.group.addButton(s)
                self.swatches[t.id] = s
                g.addWidget(s, i // 6, i % 6)
            p.add(w)
        p.section("App icon")
        self.icons = QButtonGroup(self)
        bs = []
        for k, name in look.ICONS.items():
            b = QToolButton()
            b.setIcon(app_icon(k))
            b.setIconSize(QSize(48, 48))
            b.setFixedSize(62, 62)
            b.setCheckable(True)
            b.setChecked(k == pr.icon)
            b.setToolTip(name)
            b.setAccessibleName(name)
            b.clicked.connect(lambda _=False, k=k: self._set(icon=k))
            self.icons.addButton(b)
            bs.append(b)
        p.add(row(*bs, None, spacing=4), label("Changes the window and its taskbar button. The shortcut keeps its icon.", "hint", wrap=True))
        p.section("Sounds")
        self.sound = check("Sounds for buttons and switches", lambda x: self._set(sounds=x), pr.sounds)
        self.results = check("Chime when a job is done", lambda x: self._set(results=x), pr.results)
        self.volume = slider(0, 100, pr.volume, lambda x: self._set(volume=x), done=lambda: sounds.play("select", 0.6), name="Volume")
        p.add(self.sound, self.results, field("Volume", self.volume))
        if not sounds.available():
            p.add(label("No sound output was found on this computer. On Linux, install libportaudio2.", "hint", wrap=True))
        p.v.addSpacing(8)
        p.add(row(None, button("Back to standard", self._reset, "quiet"), button("Done", self.accept, "primary")))

    def _set(self, **change) -> None:
        for k, v in change.items():
            setattr(look.prefs, k, v)
        if set(change) - {"volume", "sounds", "results"}:
            self._apply()
        else:
            look.save(look.prefs)

    def _apply(self) -> None:
        look.save(look.prefs)
        theme.apply(QApplication.instance(), reload=False)
        for s in self.swatches.values():
            s.update()

    def _reset(self) -> None:
        look.prefs = look.Prefs()
        self._apply()
        w = self.parent()
        self.accept()
        if w is not None:
            w.appearance()
