"""Appearance: themes, app icon, glass, motion and sounds. Every change shows at once and is kept."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QRectF, QSize, Qt, QTimer
from PySide6.QtGui import QColor, QIcon, QPainter, QPen
from PySide6.QtWidgets import QApplication, QButtonGroup, QDialog, QGridLayout, QVBoxLayout, QWidget

from studio.app import look, sounds, theme
from studio.app.glass import Backdrop, LiquidTool, Pane
from studio.app.widgets import Panel, button, check, field, label, row, slider

ASSETS = Path(__file__).resolve().parents[2] / "assets"


def app_icon(id: str = "") -> QIcon:
    f = ASSETS / "icons" / f"{id or look.prefs.icon}.png"
    return QIcon(str(f if f.exists() else ASSETS / "icon.png"))


class Swatch(LiquidTool):
    """A theme as a small window: its frame, its content and its accent."""

    def __init__(self, t: look.Theme):
        super().__init__()
        self.t = t
        self.setCheckable(True)
        self.setFixedSize(96, 74)
        self.setToolTip(t.name + {"dark": ", dark only", "light": ", light only"}.get(t.always, ""))
        self.setAccessibleName(t.name)

    def paintEvent(self, _) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        c = look.roles(self.t.id, look.prefs.mode)
        k = 0.03 * max(0.0, self._press)
        r = QRectF(4, 3, 88, 48).adjusted(88 * k, 48 * k, -88 * k, -48 * k)
        rad = 9 * min(self.t.corners, 1.3)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(*c["canvas"]))
        p.drawRoundedRect(r, rad, rad)
        inner = QRectF(r.x() + 22, r.y() + 6, r.width() - 28, r.height() - 12)
        p.setBrush(QColor(*c["surface"]))
        p.drawRoundedRect(inner, rad * 0.6, rad * 0.6)
        p.setBrush(QColor(*c["text2"]))
        for i in range(3):
            p.drawRoundedRect(QRectF(r.x() + 7, r.y() + 9 + i * 9, 9, 4), 2, 2)
        p.drawRoundedRect(QRectF(inner.x() + 7, inner.y() + 8, 30, 4), 2, 2)
        p.setBrush(QColor(*c["accent"]))
        p.drawRoundedRect(QRectF(inner.right() - 25, inner.bottom() - 14, 18, 8), 4, 4)
        p.setBrush(Qt.NoBrush)
        on = self.isChecked()
        p.setPen(QPen(theme.color("accent" if on or self.hasFocus() else "control", 1 if on or self.hasFocus() else 0.5), 2.2 if on else 1))
        p.drawRoundedRect(r.adjusted(-1.5, -1.5, 1.5, 1.5), rad + 1.5, rad + 1.5)
        p.setPen(theme.color("text" if on else "text2"))
        p.setFont(theme.font(11, 600 if on else 400))
        p.drawText(QRectF(0, 55, 96, 16), Qt.AlignCenter, p.fontMetrics().elidedText(self.t.name, Qt.ElideRight, 94))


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
    w = row(*bs, None, spacing=6)
    w.group = g
    return w, g


class Appearance(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Appearance")
        self.resize(720, 780)
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        self.backdrop = Backdrop()
        v.addWidget(self.backdrop)
        bv = QVBoxLayout(self.backdrop)
        bv.setContentsMargins(12, 12, 12, 12)
        pane = Pane(self.backdrop, 22)
        bv.addWidget(pane)
        v = QVBoxLayout(pane)
        v.setContentsMargins(4, 8, 4, 8)
        self.p = p = Panel()
        v.addWidget(p)
        pr = look.prefs
        # Themes and sliders change many things at once, so quick changes are gathered.
        self.later = QTimer(self, singleShot=True, interval=30, timeout=self._apply)
        self.p.v.setContentsMargins(24, 20, 24, 24)
        p.add(label("Appearance", "title"))
        p.section("Theme")
        self.mode, _ = chips([("dark", "Dark"), ("light", "Light")], pr.mode, lambda k: self._set(mode=k))
        p.add(self.mode, label("Footage and the 3D view always stay on neutral dark gray, so a theme never changes how colors in your shot look.", "hint", wrap=True))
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
            b = LiquidTool()
            b.setIcon(app_icon(k))
            b.setIconSize(QSize(56, 56))
            b.setFixedSize(72, 72)
            b.setCheckable(True)
            b.setChecked(k == pr.icon)
            b.setToolTip(name)
            b.setAccessibleName(name)
            b.clicked.connect(lambda _=False, k=k: self._set(icon=k))
            self.icons.addButton(b)
            bs.append(b)
        p.add(row(*bs, None, spacing=6), label("Changes the window and its taskbar button. The shortcut keeps its icon.", "hint", wrap=True))
        p.section("Glass")
        self.surface, _ = chips([("glass", "Liquid glass"), ("frosted", "Frosted"), ("solid", "Solid")], pr.surface, lambda k: self._set(surface=k))
        self.clarity, _ = chips([("clear", "Clear"), ("balanced", "Balanced"), ("tinted", "Tinted")], pr.clarity, lambda k: self._set(clarity=k))
        self.preset, _ = chips([(k, k) for k in look.PRESETS], next((k for k, g in look.PRESETS.items() if g == pr.glass), ""), self._preset)
        p.add(field("Material", self.surface), field("Tint", self.clarity, "Text stays readable in all of them"), field("Kind", self.preset))
        self.sliders = {}
        for k, name, tip in (("light", "Light", "How brightly the edges shine"), ("angle", "Light angle", "Where the light on the edges comes from"),
                             ("refraction", "Refraction", "How strongly the edges bend what is behind"), ("depth", "Depth", "How thick the glass looks"),
                             ("dispersion", "Dispersion", "How much the edges split colors"), ("frost", "Frost", "How blurred things look through it"),
                             ("splay", "Splay", "How far the bending fans out toward the middle")):
            s = slider(0, 360 if k == "angle" else 100, pr.glass[k], lambda x, k=k: self._glass(k, x), name=name)
            self.sliders[k] = s
            p.add(field(name, s, tip))
        self.footage = check("Color the window from the footage", lambda x: self._set(footage_colors=x), pr.footage_colors)
        self.motion = check("Liquid motion", lambda x: self._set(motion=x), pr.motion, "Drops flow and buttons give way when pressed")
        p.add(self.footage, self.motion)
        p.section("Sounds")
        self.sound = check("Glass sounds", lambda x: self._set(sounds=x), pr.sounds, "Water drops and a singing bowl for pressing, sliding and switching")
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
        if set(change) - {"volume", "sounds", "results", "motion"}:
            self.later.start()
        else:
            look.save(look.prefs)

    def _glass(self, key: str, value: int) -> None:
        look.prefs.glass = {**look.prefs.glass, key: value}
        self._mark()
        self.later.start()

    def _mark(self) -> None:
        g = self.preset.group
        g.setExclusive(False)
        for b in g.buttons():
            b.setChecked(look.PRESETS[b.key] == look.prefs.glass)
        g.setExclusive(True)

    def _preset(self, name: str) -> None:
        look.prefs.glass = dict(look.PRESETS[name])
        for k, s in self.sliders.items():
            s.blockSignals(True)
            s.setValue(look.prefs.glass[k])
            s.blockSignals(False)
        self._mark()
        self.later.start()

    def _apply(self) -> None:
        look.save(look.prefs)
        theme.apply(QApplication.instance(), reload=False)
        self.backdrop.rebuild()
        for s in self.swatches.values():
            s.update()

    def _reset(self) -> None:
        look.prefs = look.Prefs()
        self._apply()
        w = self.parent()
        self.accept()
        if w is not None:
            w.appearance()
