"""Liquid glass: panes that bend, tint and light up what is behind them.

It behaves like a lens, not like a blurred panel. The optics (Snell's law for a rounded rim), the spring and the way the drop
flows between items are translated from Sorty, the measured tint from AeroFlow (both MIT, same author).

Layers: ``Backdrop`` paints the window's soft picture, made of the theme's colors and those of the current frame. ``Pane`` floats
on it. A pane with a ``source`` floats on the footage instead and bends that.
"""

from __future__ import annotations

import functools
import math
import time

import cv2
import numpy as np
from PySide6.QtCore import QEvent, QPointF, QRect, QRectF, Qt, QTimer
from PySide6.QtGui import (
    QBrush,
    QColor,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QRadialGradient,
)
from PySide6.QtWidgets import (
    QPushButton,
    QStyle,
    QStyleOptionButton,
    QStyleOptionToolButton,
    QStylePainter,
    QToolButton,
    QWidget,
)

from studio.app import look, sounds, theme

EDGE = 60  # widest curved edge, in pixels
STRENGTH = 125  # most that the edge can shift what is behind it


# --- optics ----------------------------------------------------------------
@functools.cache
def _profile(samples: int = 128) -> np.ndarray:
    """How strongly light bends at each distance from the edge: Snell's law for a quarter of a squircle."""
    t = (np.arange(samples) + 0.5) / samples

    def height(x):
        return (1 - (1 - np.clip(x, 0, 1)) ** 4) ** 0.25
    incoming = np.arctan((height(t + 0.001) - height(t - 0.001)) / 0.002)
    bend = height(t) * np.tan(incoming - np.arcsin(np.sin(incoming) / 1.5))
    return bend / bend.max()


@functools.lru_cache(24)
def _lens(w: int, h: int, radius: float, edge: float, splay: float) -> tuple[np.ndarray, np.ndarray]:
    """Direction and share of the shift for every pixel. The edge shows what lies further in, as a lens does."""
    corner = min(radius, w / 2, h / 2)
    x, y = np.meshgrid(np.arange(w) + 0.5 - w / 2, np.arange(h) + 0.5 - h / 2)
    cx, cy = np.abs(x) - (w / 2 - corner), np.abs(y) - (h / 2 - corner)
    ox, oy = np.maximum(cx, 0), np.maximum(cy, 0)
    length = np.hypot(ox, oy)
    depth = corner - length - np.minimum(np.maximum(cx, cy), 0)
    p = _profile()
    bend = np.where((depth > 0) & (depth < edge), p[np.clip(depth / edge * len(p), 0, len(p) - 1).astype(int)], 0)
    inner = min(w, h) / 2
    if splay:
        bend = np.where((depth > 0) & (depth < inner), np.maximum(bend, splay * 0.55 * np.clip(1 - depth / inner, 0, 1) ** 1.5), bend)
    flat, some = length == 0, np.maximum(length, 1e-6)
    nx, ny = np.where(flat, cx > cy, ox / some), np.where(flat, cx <= cy, oy / some)
    return (-np.sign(x) * nx * bend).astype(np.float32), (-np.sign(y) * ny * bend).astype(np.float32)


def refract(img: np.ndarray, radius: float, scale: float = 1.0, controls: bool = False) -> np.ndarray:
    """What a pane shows of the RGB picture behind it. ``scale`` is picture pixels per screen pixel."""
    g, (h, w) = look.prefs.glass, img.shape[:2]
    frost = g["frost"] / 100
    blur = (frost * 20 + (0 if controls else 7 * min(1, frost / 0.1) * 0.4)) * scale
    if blur > 0.3:
        img = cv2.GaussianBlur(img, (0, 0), blur)
    share, split = g["refraction"] / 100, g["dispersion"] / 100 * 0.35
    edge = max(2.0, min(EDGE * g["depth"] / 100 * scale, min(w, h) / 2.1))
    reach = min(STRENGTH * share * scale, min(w, h) * 0.92 * min(1, share * 1.3) / (1 + split))
    if reach < 0.5:
        return img
    dx, dy = _lens(w, h, radius * scale, edge, g["splay"] / 100)
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    # Blue bends more than red, which gives the rim its faint color.
    parts = [cv2.remap(img[..., k], gx + dx * reach * s, gy + dy * reach * s, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
             for k, s in enumerate((1 - split, 1, 1 + split))]
    out = np.dstack(parts).astype(np.float32)
    gray = out @ np.float32([0.299, 0.587, 0.114])
    return np.clip(gray[..., None] + (out - gray[..., None]) * 1.5, 0, 255).astype(np.uint8)


def needed_tint(behind: np.ndarray, c: dict, texts: tuple[str, ...], least: float) -> float:
    """The clearest tint at which every text color reaches 4.5 to 1 over the lightest and darkest parts behind it."""
    small = cv2.resize(behind, (24, 24), interpolation=cv2.INTER_AREA).reshape(-1, 3)
    order = small.astype(int) @ [2, 7, 1]
    worst = [tuple(int(v) for v in small[i]) for i in (order.argmin(), order.argmax())]
    for k in range(int(least * 50), 50):
        if all(look.contrast(c[t], look.mix(c["tint"], w, k / 50)) >= 4.5 for t in texts for w in worst):
            return k / 50
    return 1.0


def rounded(r: QRectF, radius: float) -> QPainterPath:
    p = QPainterPath()
    p.addRoundedRect(r, radius, radius)
    return p


def to_image(rgb: np.ndarray) -> QImage:
    rgb = np.ascontiguousarray(rgb)
    return QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.shape[1] * 3, QImage.Format_RGB888).copy()


def paint_rim(p: QPainter, r: QRectF, radius: float, strength: float = 1.0) -> None:
    """Light catching the rim, brightest where it faces the light and on the opposite side."""
    g, dark = look.prefs.glass, theme.is_dark()
    a = math.radians(g["angle"] - 90)
    d = QPointF(math.cos(a) * r.width() / 2, math.sin(a) * r.height() / 2)
    grad = QLinearGradient(r.center() - d, r.center() + d)
    for at, alpha in zip((0, 0.28, 0.62, 1), (0.85, 0.18, 0.08, 0.65) if dark else (1, 0.55, 0.4, 0.95)):
        grad.setColorAt(at, QColor.fromRgbF(1, 1, 1, min(1.0, alpha * g["light"] / 80 * strength)))
    p.setBrush(Qt.NoBrush)
    p.setPen(QPen(QColor(0, 0, 0, 90) if dark else QColor(16, 20, 30, 46), 1))
    p.drawPath(rounded(r.adjusted(0.5, 0.5, -0.5, -0.5), radius - 0.5))
    p.setPen(QPen(QBrush(grad), 1.4))
    p.drawPath(rounded(r.adjusted(1.2, 1.2, -1.2, -1.2), radius - 1.2))


# --- the window's picture --------------------------------------------------
class Backdrop(QWidget):
    """Soft colors behind everything, and the shadows of the panes floating on it."""

    SCALE = 0.25  # it is so soft that a quarter of the pixels shows all of it

    def __init__(self):
        super().__init__()
        self.setObjectName("backdrop")
        self.panes: list[Pane] = []
        self.picture: np.ndarray | None = None
        self.version = 0
        self._photo: np.ndarray | None = None
        self._shown = None
        self._waiting, self._changed = None, 0.0
        self._calm = QTimer(self, singleShot=True, interval=520, timeout=lambda: self.set_frame(self._waiting))

    def set_frame(self, rgb: np.ndarray | None) -> None:
        """Colors of the footage. The window follows calmly: at most twice a second, and only noticeable changes."""
        if rgb is not None and self._photo is not None and time.perf_counter() - self._changed < 0.5:
            self._waiting = rgb
            if not self._calm.isActive():
                self._calm.start()
            return
        if rgb is not None and look.prefs.footage_colors and look.prefs.surface != "solid":
            small = cv2.resize(rgb, (32, 18), interpolation=cv2.INTER_AREA).astype(np.float32)
        else:
            small = None
        if (small is None) == (self._photo is None) and (small is None or np.abs(small - self._photo).mean() < 5):
            return
        self._photo, self._changed = small, time.perf_counter()
        self.rebuild()

    def rebuild(self) -> None:
        w, h = max(8, int(self.width() * self.SCALE)), max(8, int(self.height() * self.SCALE))
        c = theme.C
        ground, accent = np.float32(c["canvas"]), np.float32(c["accent"])
        if look.prefs.surface == "solid":
            img = np.broadcast_to(ground, (h, w, 3)).copy()
        else:
            y, x = np.mgrid[0:h, 0:w].astype(np.float32)
            x, y = x / w, y / h
            dark = theme.is_dark()
            down = np.clip(0.2 * (1 - x) + 0.9 * y, 0, 1)[..., None]
            glow = np.clip(1 - np.hypot(x / 1.05, y / 0.85), 0, 1)[..., None]
            img = ground + (accent - ground) * (0.13 if dark else 0.16) * down
            img = img + (accent - img) * (0.26 if dark else 0.3) * glow**1.4
            if self._photo is not None:
                photo = cv2.GaussianBlur(cv2.resize(self._photo, (w, h), interpolation=cv2.INTER_CUBIC), (0, 0), w / 14)
                gray = photo.mean(2, keepdims=True)
                photo = np.clip(gray + (photo - gray) * 1.7, 0, 255)
                img = img + ((photo * 0.62 if dark else 127 + photo * 0.5) - img) * (0.27 if dark else 0.3)
            img += np.random.default_rng(1).uniform(-0.7, 0.7, (h, w, 1))  # avoids visible steps in the gradients
        self.picture = np.clip(img, 0, 255).astype(np.uint8)
        self.version += 1
        self.update()
        for q in self.panes:
            q.update()

    def resizeEvent(self, _) -> None:
        self.rebuild()

    def crop(self, r: QRect) -> np.ndarray:
        """The part of the picture behind a rectangle of this widget, at ``SCALE``."""
        s, (h, w) = self.SCALE, self.picture.shape[:2]
        x0, y0 = min(w - 2, max(0, int(r.x() * s))), min(h - 2, max(0, int(r.y() * s)))
        return self.picture[y0:max(y0 + 2, min(h, int((r.y() + r.height()) * s))), x0:max(x0 + 2, min(w, int((r.x() + r.width()) * s)))]

    def paintEvent(self, _) -> None:
        if self.picture is None:
            self.rebuild()
        places = tuple((q.mapTo(self, q.rect().topLeft()).toTuple(), q.size().toTuple(), q.radius) for q in self.panes if q.isVisible())
        key = (self.version, places)
        if self._shown is None or self._shown[0] != key:
            h, w = self.picture.shape[:2]
            shade = np.zeros((h, w), np.float32)
            for (x, y), (pw, ph), r in places:
                m = QImage(w, h, QImage.Format_Grayscale8)
                m.fill(0)
                p = QPainter(m)
                p.setRenderHint(QPainter.Antialiasing)
                p.scale(self.SCALE, self.SCALE)
                p.fillPath(rounded(QRectF(x, y + 10, pw, ph), r), Qt.white)
                p.end()
                a = np.frombuffer(m.constBits(), np.uint8).reshape(h, m.bytesPerLine())[:, :w]
                shade = np.maximum(shade, cv2.GaussianBlur(a.astype(np.float32) / 255, (0, 0), 16 * self.SCALE))
            dim = 1 - shade[..., None] * (0.42 if theme.is_dark() else 0.16)
            self._shown = key, to_image((self.picture * dim).astype(np.uint8))
        p = QPainter(self)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        p.drawImage(self.rect(), self._shown[1])


class Pane(QWidget):
    """A floating pane of glass. Its children need no background of their own."""

    def __init__(self, backdrop: Backdrop | None = None, radius: float = 20, source=None, texts: tuple[str, ...] = ("text", "text2", "text3")):
        super().__init__()
        self.backdrop, self.radius, self.source, self.texts = backdrop, radius, source, texts
        self.flow: Flow | None = None
        self._cache = None
        if backdrop:
            backdrop.panes.append(self)

    def _behind(self) -> tuple[np.ndarray, float, object]:
        if self.source:
            img = self.source(self)
            if img is not None:
                return img, img.shape[1] / max(1, self.width()), None
        b = self.backdrop or theme.backdrop_of(self)
        if b is None or b.picture is None:
            return np.broadcast_to(np.uint8(theme.C["canvas"]), (8, 8, 3)).copy(), 0.25, 0
        r = QRect(self.mapTo(b, self.rect().topLeft()), self.size())
        return b.crop(r), b.SCALE, (b.version, r.getRect())

    def paintEvent(self, _) -> None:
        p = QPainter(self)
        p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        r, c, pr = QRectF(self.rect()), theme.C, look.prefs
        shape = rounded(r.adjusted(0.5, 0.5, -0.5, -0.5), self.radius)
        if pr.surface == "solid":
            p.fillPath(shape, QColor(*c["surface"]))
            p.setPen(QPen(QColor(*c["line"]), 1))
            p.drawPath(shape)
        else:
            behind, scale, key = self._behind()
            key = None if key is None else (key, theme.generation, self.width(), self.height())
            if key is None or self._cache is None or self._cache[0] != key:
                if pr.surface == "frosted":
                    out, least = cv2.GaussianBlur(behind, (0, 0), max(0.5, 24 * scale)), 0.62
                else:
                    out = refract(behind, self.radius, scale, controls=self.source is not None)
                    least = {"clear": 0.34, "balanced": 0.52, "tinted": 0.74}[pr.clarity]
                self._cache = key, to_image(out), needed_tint(out, c, self.texts, least)
            _, img, tint = self._cache
            p.save()
            p.setClipPath(shape)
            p.drawImage(r, img)
            p.fillRect(r, QColor(*c["tint"], int(255 * tint)))
            if pr.surface == "glass":
                shine = QLinearGradient(0, 0, 0, min(46.0, r.height() * 0.6))
                light = pr.glass["light"] / 100
                shine.setColorAt(0, QColor(255, 255, 255, int((34 if theme.is_dark() else 110) * light)))
                shine.setColorAt(1, QColor(255, 255, 255, 0))
                p.fillRect(r, shine)
            p.restore()
            if pr.surface == "glass":
                paint_rim(p, r, self.radius, 1.0 if self.source else 0.62)
            else:
                p.setPen(QPen(QColor(*c["text"], 34), 1))
                p.drawPath(shape)
        if self.flow:
            self.flow.paint(p)


class Corners(QWidget):
    """Rounds the corners of something that cannot do it itself, such as the footage, and gives it a rim."""

    def __init__(self, parent: QWidget, radius: float = 18):
        super().__init__(parent)
        self.radius = radius
        self.setAttribute(Qt.WA_TransparentForMouseEvents)

    def paintEvent(self, _) -> None:
        b = theme.backdrop_of(self)
        p = QPainter(self)
        p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        r = QRectF(self.rect())
        out = QPainterPath()
        out.addRect(r)
        out = out.subtracted(rounded(r, self.radius))
        if b is not None and b.picture is not None:
            p.save()
            p.setClipPath(out)
            p.translate(-self.mapTo(b, self.rect().topLeft()))
            p.drawImage(b.rect(), b._shown[1] if b._shown else to_image(b.picture))
            p.restore()
        if look.prefs.surface == "glass":
            paint_rim(p, r, self.radius, 0.45)


# --- motion ----------------------------------------------------------------
STIFFNESS, DAMPING = 260, 25
_SLOWS = DAMPING / 2
_SWINGS = math.sqrt(STIFFNESS - _SLOWS**2)


def travel_at(start: float, to: float, velocity: float, seconds: float) -> tuple[float, float]:
    """Place and velocity of a spring after some seconds."""
    away = start - to
    turn = (velocity + _SLOWS * away) / _SWINGS
    fades, c, s = math.exp(-_SLOWS * seconds), math.cos(_SWINGS * seconds), math.sin(_SWINGS * seconds)
    place = fades * (away * c + turn * s)
    return to + place, fades * _SWINGS * (turn * c - away * s) - _SLOWS * place


class Flow:
    """Marks the chosen button of a group with a drop of glass that flows to the next one, stretching with its speed."""

    def __init__(self, pane: Pane, buttons: list, vertical: bool):
        self.pane, self.buttons, self.vertical = pane, buttons, vertical
        self.place: float | None = None
        self.velocity = 0.0
        self.start = (0.0, 0.0, 0.0)
        self.begun = 0.0
        self.timer = QTimer(pane, interval=12, timeout=self._step)
        self.timer.setTimerType(Qt.PreciseTimer)
        for b in buttons:
            b.toggled.connect(lambda on: self.go() if on else None)
            b.pressed.connect(lambda b=b: self._sound(b))
        pane.flow = self
        pane.installEventFilter(_Resized(pane, self))

    def _sound(self, b) -> None:
        n = max(1, len(self.buttons) - 1)
        sounds.play("flow" if self.vertical else "select", 1 - self.buttons.index(b) / n if self.vertical else self.buttons.index(b) / n)

    def chosen(self):
        return next((b for b in self.buttons if b.isChecked()), None)

    def _goal(self, b) -> float:
        return b.y() if self.vertical else b.x()

    def go(self, jump: bool = False) -> None:
        b = self.chosen()
        if b is None:
            return
        to = float(self._goal(b))
        if jump or self.place is None or not look.prefs.motion or not self.pane.isVisible():
            self.place, self.velocity = to, 0.0
            self.timer.stop()
        elif abs(to - self.place) > 0.5:
            self.start, self.begun = (self.place, to, self.velocity), time.perf_counter()
            self.timer.start()
        self.pane.update()

    def _step(self) -> None:
        a, to, v = self.start
        self.place, self.velocity = travel_at(a, to, v, time.perf_counter() - self.begun)
        if abs(self.place - to) < 0.3 and abs(self.velocity) < 8:
            self.place, self.velocity = to, 0.0
            self.timer.stop()
        self.pane.update()

    def paint(self, p: QPainter) -> None:
        b = self.chosen()
        if b is None or not b.isVisible():
            return
        if self.place is None:
            self.place = float(self._goal(b))
        fast = min(abs(self.velocity) * 0.00016, 0.3)
        lift = 1 + min(0.06, abs(self.velocity) * 0.0002)
        along, across = (1 + fast) * lift, (1 - fast * 0.35) * lift
        w, h = b.width() * (across if self.vertical else along), b.height() * (along if self.vertical else across)
        cx = b.x() + b.width() / 2 if self.vertical else self.place + b.width() / 2
        cy = self.place + b.height() / 2 if self.vertical else b.y() + b.height() / 2
        paint_drop(p, QRectF(cx - w / 2, cy - h / 2, w, h), min(h / 2, 16.0))


class _Resized(QWidget):
    """Follows layout changes at once: they are not movements."""

    def __init__(self, parent, flow):
        super().__init__(parent)
        self.flow_ = flow
        self.hide()

    def eventFilter(self, _, e) -> bool:
        if e.type() in (QEvent.Resize, QEvent.Show, QEvent.LayoutRequest):
            QTimer.singleShot(0, lambda: self.flow_.go(jump=not self.flow_.timer.isActive()))
        return False


def paint_drop(p: QPainter, r: QRectF, radius: float) -> None:
    dark, glass = theme.is_dark(), look.prefs.surface == "glass"
    c = theme.C
    if not glass:
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(*c["pressed"]))
        p.drawRoundedRect(r, radius, radius)
        return
    g = QLinearGradient(r.topLeft(), r.bottomLeft())
    for at, alpha in ((0, 0.2), (1, 0.08)) if dark else ((0, 0.9), (1, 0.5)):
        g.setColorAt(at, QColor.fromRgbF(1, 1, 1, alpha))
    p.setPen(Qt.NoPen)
    p.setBrush(QColor(0, 0, 0, 46 if dark else 20))
    p.drawRoundedRect(r.translated(0, 1.5), radius, radius)
    p.setBrush(QBrush(g))
    p.drawRoundedRect(r, radius, radius)
    p.setBrush(QColor(*c["accent"], 40 if dark else 26))
    p.drawRoundedRect(r, radius, radius)
    paint_rim(p, r, radius, 0.8)


class _Liquid:
    """A button that gives way when pressed, lights up under the pointer and springs back."""

    def _liquid(self) -> None:
        self._press, self._speed, self._at, self._goal = 0.0, 0.0, QPointF(), 0.0
        self._anim = QTimer(self, interval=12, timeout=self._spring)
        self._anim.setTimerType(Qt.PreciseTimer)

    def mousePressEvent(self, e) -> None:
        if e.button() == Qt.LeftButton and self.isEnabled():
            self._at = e.position()
            if self.property("quietly") is None:
                y = self.mapTo(self.window(), QPointF(0, 0)).y() / max(1, self.window().height())
                sounds.play("press", 1 - y)
            self._to(1.0)
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e) -> None:
        self._at = e.position()
        super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e) -> None:
        self._to(0.0)
        super().mouseReleaseEvent(e)

    def _to(self, goal: float) -> None:
        self._goal = goal
        if look.prefs.motion and look.prefs.surface == "glass":
            self._anim.start()
        else:
            self._press = self._speed = 0.0

    def _spring(self) -> None:
        dt = 0.012
        self._speed += (420 * (self._goal - self._press) - 26 * self._speed) * dt
        self._press += self._speed * dt
        if self._goal == 0 and abs(self._press) < 0.01 and abs(self._speed) < 0.1:
            self._press = self._speed = 0.0
            self._anim.stop()
        self.update()

    def _paint(self, option, control, complex_control=False) -> None:
        p = QStylePainter(self)
        p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        if self._press:
            c, s = QPointF(self.rect().center()), 1 - 0.045 * self._press
            p.translate(c)
            p.scale(s, 1 - 0.07 * self._press)
            p.translate(-c)
        self.initStyleOption(option)
        (p.drawComplexControl if complex_control else p.drawControl)(control, option)
        if self._press > 0.02:
            g = QRadialGradient(self._at, 80)
            g.setColorAt(0, QColor.fromRgbF(1, 1, 1, min(1.0, max(0.0, self._press) * (0.26 if theme.is_dark() else 0.75))))
            g.setColorAt(1, QColor(255, 255, 255, 0))
            r = QRectF(self.rect())
            p.fillPath(rounded(r, min(r.height() / 2, 15)), g)


class LiquidButton(_Liquid, QPushButton):
    def __init__(self, text: str = ""):
        super().__init__(text)
        self._liquid()

    def paintEvent(self, _) -> None:
        self._paint(QStyleOptionButton(), QStyle.CE_PushButton)


class LiquidTool(_Liquid, QToolButton):
    def __init__(self):
        super().__init__()
        self._liquid()

    def paintEvent(self, _) -> None:
        self._paint(QStyleOptionToolButton(), QStyle.CC_ToolButton, True)
