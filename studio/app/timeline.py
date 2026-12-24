"""Timeline: range handles, playhead, and a solve lane that shows where the camera can be trusted."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

from studio.app import theme
from studio.app.state import Studio
from studio.compositing.matte import MaskFiles
from studio.tracking.solver import INTERPOLATED, UNSOLVED

PAD = 14


class Timeline(QWidget):
    def __init__(self, st: Studio, parent=None):
        super().__init__(parent)
        self.st = st
        self.setFixedHeight(84)
        self.setMouseTracking(True)
        self.setAccessibleName("Timeline")
        self.lane = "solve"
        self._drag = None
        self._mask_frames = (np.zeros(0, int), np.zeros(0, int))
        for s in (st.frameChanged, st.rangeChanged, st.solveChanged, st.mediaChanged):
            s.connect(lambda *_: self.update())
        st.layersChanged.connect(self.refresh_masks)
        st.masksChanged.connect(lambda *_: self.refresh_masks())

    def set_lane(self, lane: str) -> None:
        self.lane = lane
        self.refresh_masks()

    def refresh_masks(self) -> None:
        if self.lane == "masks" and self.st.layer:
            f = MaskFiles(self.st.project, self.st.layer_id)
            self._mask_frames = np.array(f.frames(), int), np.array(f.keys(), int)
        else:
            self._mask_frames = (np.zeros(0, int), np.zeros(0, int))
        self.update()

    def _x(self, f):
        return PAD + np.asarray(f) / max(1, self.st.frame_count - 1) * (self.width() - 2 * PAD)

    def _f(self, x: float) -> int:
        return int(round((x - PAD) / max(1, self.width() - 2 * PAD) * (self.st.frame_count - 1)))

    def paintEvent(self, _) -> None:
        p = QPainter(self)
        n = self.st.frame_count
        if not n:
            return
        p.setRenderHint(QPainter.Antialiasing)
        w, a, b = self.width(), *self.st.project.frame_range
        xa, xb = float(self._x(a)), float(self._x(b))
        p.setPen(Qt.NoPen)
        p.setBrush(theme.color("well"))
        p.drawRoundedRect(QRectF(PAD - 4, 24, w - 2 * PAD + 8, 50), 8, 8)
        p.setBrush(theme.color("raised"))
        p.drawRoundedRect(QRectF(xa - 4, 24, max(1, xb - xa) + 8, 50), 8, 8)
        # ruler
        p.setFont(theme.font(11, tabular=True))
        step = next((s for s in (1, 2, 5, 10, 25, 50, 100, 250, 500, 1000, 2500, 5000, 10000, 25000, 50000) if s / n * w > 64), n)
        for f in range(0, n, step):
            x = float(self._x(f))
            p.setPen(theme.color("control"))
            p.drawLine(QPointF(x, 18), QPointF(x, 23))
            p.setPen(theme.color("text3"))
            p.drawText(QRectF(x - 40, 2, 80, 15), Qt.AlignCenter, str(f))
        if self.lane == "solve":
            self._solve_lane(p)
        elif self.lane == "masks":
            self._mask_lane(p)
        # range handles
        for x, s in ((xa, 1), (xb, -1)):
            p.setPen(Qt.NoPen)
            p.setBrush(theme.color("text2"))
            p.drawRoundedRect(QRectF(x - (4 if s > 0 else 0), 24, 4, 50), 1.5, 1.5)
        x = float(self._x(self.st.frame))
        p.setPen(QPen(theme.color("text"), 1.5))
        p.drawLine(QPointF(x, 20), QPointF(x, 78))
        p.setBrush(theme.color("text"))
        p.setPen(Qt.NoPen)
        p.drawPolygon(QPolygonF([QPointF(x - 5, 17), QPointF(x + 5, 17), QPointF(x, 24)]))

    def _solve_lane(self, p: QPainter) -> None:
        s = self.st.solve
        if s is None:
            return
        px = max(1.0, self.st.project.media["width"] / 1920)
        # One bar per screen column: worst status, highest error.
        cols = self._x(s.frames).astype(int)
        u, first = np.unique(cols, return_index=True)
        worst = np.maximum.reduceat(s.status, first)
        err = np.maximum.reduceat(np.nan_to_num(s.error, nan=0.0), first)
        wid = max(1.0, (self.width() - 2 * PAD) / max(1, self.st.frame_count))
        end = self.width() - PAD
        for x, stt, e in zip(u, worst, err):
            if stt == UNSOLVED:
                p.fillRect(QRectF(x, 26, min(wid + 0.5, end - x), 46), theme.color("bad", 0.45))
                continue
            h = 4 + 40 * min(1.0, e / (1.5 * px))
            c = "good" if e < 0.6 * px else "warn" if e < 1.2 * px else "bad"
            p.fillRect(QRectF(x, 72 - h, min(wid + 0.5, end - x), h), theme.color(c, 0.4 if stt == INTERPOLATED else 0.8))
        for c in (self.st.tracks.cuts if self.st.tracks is not None else []):
            p.setPen(QPen(theme.color("accent"), 1.5, Qt.DashLine))
            x = float(self._x(c))
            p.drawLine(QPointF(x, 24), QPointF(x, 74))

    def _mask_lane(self, p: QPainter) -> None:
        x = self.st.layer
        if x is None:
            return
        have, keys = self._mask_frames
        if len(have):
            c = theme.color(x.color, 0.55)
            wid = max(1.0, (self.width() - 2 * PAD) / self.st.frame_count)
            cut = np.flatnonzero(np.diff(have) > 1)
            for a, b in zip(np.concatenate([[have[0]], have[cut + 1]]), np.concatenate([have[cut], [have[-1]]])):
                xa, xb = float(self._x(a)), float(self._x(b))
                p.fillRect(QRectF(xa, 44, max(wid, xb - xa), 14), c)
        p.setPen(QPen(theme.color("on_ink"), 1))
        p.setBrush(theme.color("text"))
        for k in keys:
            q = float(self._x(k))
            p.drawPolygon(QPolygonF([QPointF(q, 43), QPointF(q + 7, 51), QPointF(q, 59), QPointF(q - 7, 51)]))

    def _hit(self, x: float, y: float) -> str:
        a, b = self.st.project.frame_range
        if y > 24:
            if abs(x - float(self._x(a)) + 2) < 6:
                return "in"
            if abs(x - float(self._x(b)) - 2) < 6:
                return "out"
        return "head"

    def mousePressEvent(self, e) -> None:
        if self.st.frame_count and e.button() == Qt.LeftButton:
            self._drag = self._hit(e.position().x(), e.position().y())
            if self._drag == "head":
                self.st.set_frame(self._f(e.position().x()))
            else:
                self.st.checkpoint()

    def mouseMoveEvent(self, e) -> None:
        if not self.st.frame_count:
            return
        x = e.position().x()
        if not self._drag:
            h = self._hit(x, e.position().y())
            self.setCursor(Qt.SizeHorCursor if h != "head" else Qt.ArrowCursor)
            self.setToolTip({"in": "Start of the range", "out": "End of the range"}.get(h, f"Frame {min(max(self._f(x), 0), self.st.frame_count - 1)}"))
            return
        f = min(max(self._f(x), 0), self.st.frame_count - 1)
        if self._drag == "head":
            self.st.set_frame(f)
        else:
            a, b = self.st.project.frame_range
            self.st.project.data["range"] = [min(f, b), b] if self._drag == "in" else [a, max(f, a)]
            self.st.rangeChanged.emit()

    def mouseReleaseEvent(self, _) -> None:
        if self._drag in ("in", "out"):
            self.st.save()
        self._drag = None
