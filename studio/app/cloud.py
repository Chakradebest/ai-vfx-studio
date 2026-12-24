"""3D view of the solved scene: camera path, frustum, points, ground grid. Drawn on the CPU.

Sparse clouds are a few thousand points, so a NumPy projection is instant and works on every machine,
including remote sessions without OpenGL.
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

from studio.app import theme
from studio.app.state import Studio
from studio.core.transforms import apply_similarity, cv_poses_to_blender
from studio.tracking.solver import UNSOLVED


class CloudView(QWidget):
    picked = Signal(int)

    def __init__(self, st: Studio, parent=None):
        super().__init__(parent)
        self.st = st
        self.setMinimumSize(420, 260)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setAccessibleName("3D scene view")
        self.yaw, self.pitch, self.dist = -0.9, 0.45, 12.0
        self.target = np.zeros(3)
        self.through_camera = False
        self.min_conf = 0.0
        self.color_by = "footage"
        self.picks: list[int] = []
        self.picking = False
        self._drag = None
        self._xyz = np.zeros((0, 3))
        self._id = self._cams = None
        st.projectChanged.connect(self.refresh)
        st.solveChanged.connect(self.refresh)
        st.frameChanged.connect(lambda *_: self.update())

    def refresh(self) -> None:
        s = self.st.solve
        self.picks = []
        if s is None:
            self._xyz, self._cams, self._id = np.zeros((0, 3)), None, None
        else:
            self._xyz = apply_similarity(self.st.alignment, s.xyz)
            self._cams = cv_poses_to_blender(s.r, s.t, self.st.alignment)
            key = (s.meta["id"], str(self.st.project.data["alignment"]))
            if key != self._id:
                self._id = key
                self.frame_all()
        self.update()

    def frame_all(self) -> None:
        if len(self._xyz):
            lo, hi = np.percentile(self._xyz, (8, 92), axis=0)
            c = self._cams[:, :3, 3]
            lo, hi = np.minimum(lo, c.min(0)), np.maximum(hi, c.max(0))
            self.target = (lo + hi) / 2
            self.dist = float(np.linalg.norm(hi - lo)) * 1.25 + 1e-3
        self.update()

    def _view(self):
        """World-to-view rotation, eye and focal length. View axes: x right, y up, -z forward."""
        if self.through_camera and self._cams is not None:
            i = self.st.solve.index(self.st.frame)
            m, info = self._cams[i], self.st.project.media
            s = min((self.width() - 24) / info["width"], (self.height() - 24) / info["height"])
            return m[:3, :3].T, m[:3, 3], float(self.st.solve.focal[i]) * s
        cy, sy, cp, sp = np.cos(self.yaw), np.sin(self.yaw), np.cos(self.pitch), np.sin(self.pitch)
        back = np.array([cy * cp, sy * cp, sp])
        right = np.array([-sy, cy, 0])
        r = np.stack([right, np.cross(back, right), back])
        return r, self.target + back * self.dist, 1.1 * self.height()

    def _project(self, p: np.ndarray):
        r, eye, f = self._view()
        q = (np.asarray(p) - eye) @ r.T
        z = -q[:, 2]
        near = max(1e-6, self.dist * 1e-3)
        with np.errstate(divide="ignore", invalid="ignore"):
            uv = np.stack([self.width() / 2 + f * q[:, 0] / z, self.height() / 2 - f * q[:, 1] / z], 1)
        uv[z < near] = np.nan
        return uv, z

    def _lines(self, p: QPainter, a: np.ndarray, b: np.ndarray) -> None:
        r, eye, _ = self._view()
        near = max(1e-6, self.dist * 2e-2)
        za, zb = -((a - eye) @ r.T)[:, 2], -((b - eye) @ r.T)[:, 2]
        keep = (za > near) | (zb > near)
        a, b, za, zb = a[keep].copy(), b[keep].copy(), za[keep], zb[keep]
        for u, v, zu, zv in ((a, b, za, zb), (b, a, zb, za)):
            m = zu <= near
            t = ((near * 1.01 - zu[m]) / (zv[m] - zu[m]))[:, None]
            u[m] = u[m] + t * (v[m] - u[m])
        ua, ub = self._project(a)[0], self._project(b)[0]
        lim = 1e5
        for x, y in zip(ua, ub):
            if np.isfinite(x).all() and np.isfinite(y).all() and np.abs(x).max() < lim and np.abs(y).max() < lim:
                p.drawLine(QPointF(*x), QPointF(*y))

    def paintEvent(self, _) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), theme.stage("well"))
        s = self.st.solve
        if s is None:
            return
        p.setRenderHint(QPainter.Antialiasing)
        # ground grid, spacing in whole scene units
        g = 10 ** np.floor(np.log10(max(self.dist / 3, 1e-3)))
        n = 20
        c = np.round(self.target[:2] / g) * g
        t = np.arange(-n, n + 1) * g
        p.setPen(QPen(theme.stage("line"), 1))
        z0 = np.zeros(len(t))
        self._lines(p, np.stack([c[0] + t, z0 + c[1] - n * g, z0], 1), np.stack([c[0] + t, z0 + c[1] + n * g, z0], 1))
        self._lines(p, np.stack([z0 + c[0] - n * g, c[1] + t, z0], 1), np.stack([z0 + c[0] + n * g, c[1] + t, z0], 1))
        for ax, col in ((0, "bad"), (1, "good"), (2, "accent")):
            e = np.zeros((1, 3))
            e[0, ax] = self.dist * 0.1
            p.setPen(QPen(theme.stage(col), 2))
            self._lines(p, np.zeros((1, 3)), e)
        self._points(p)
        # camera path, broken where frames are unsolved
        ctr = self._cams[:, :3, 3]
        step = max(1, len(ctr) // 1500)
        ok = s.status[::step] != UNSOLVED
        a, b = ctr[::step][:-1], ctr[::step][1:]
        m = ok[:-1] & ok[1:]
        if not self.through_camera:
            p.setPen(QPen(theme.stage("text2"), 1.6))
            self._lines(p, a[m], b[m])
            self._frustum(p, s.index(self.st.frame))
        for k, i in enumerate(self.picks):
            uv = self._project(self._xyz[i:i + 1])[0][0]
            if np.isfinite(uv).all():
                p.setPen(QPen(theme.stage("accent"), 2))
                p.setBrush(Qt.NoBrush)
                p.drawEllipse(QPointF(*uv), 7, 7)
                p.setFont(theme.font(12, 600))
                p.drawText(QPointF(uv[0] + 10, uv[1] + 4), str(k + 1))

    def visible_points(self) -> np.ndarray:
        return self.st.solve.conf >= self.min_conf

    def _points(self, p: QPainter) -> None:
        s = self.st.solve
        m = np.flatnonzero(self.visible_points())
        uv, z = self._project(self._xyz[m])
        ok = np.isfinite(uv).all(1)
        ok &= (np.nan_to_num(uv) >= 2).all(1) & (np.nan_to_num(uv) < [self.width() - 3, self.height() - 3]).all(1)
        m, uv, z = m[ok], uv[ok].astype(int), z[ok]
        if self.color_by == "footage":
            c = np.clip(s.rgb[m].astype(int) + 30, 0, 255).astype(np.uint8)
        else:
            v = s.conf[m] if self.color_by == "confidence" else 1 - np.clip(s.point_err[m] / 1.5, 0, 1)
            lo, hi = (np.array(theme.stage(k).getRgb()[:3], float) for k in ("bad", "good"))
            c = (lo + (hi - lo) * v[:, None]).astype(np.uint8)
        o = np.argsort(-z)
        uv, c = uv[o], c[o]
        buf = np.zeros((self.height(), self.width(), 4), np.uint8)
        for dy in range(-1, 2):
            for dx in range(-1, 2):
                if abs(dx) + abs(dy) < 2:
                    buf[uv[:, 1] + dy, uv[:, 0] + dx, :3] = c
                    buf[uv[:, 1] + dy, uv[:, 0] + dx, 3] = 255
        img = QImage(buf.data, buf.shape[1], buf.shape[0], buf.shape[1] * 4, QImage.Format_RGBA8888)
        p.drawImage(0, 0, img)

    def _frustum(self, p: QPainter, i: int) -> None:
        info, m, f = self.st.project.media, self._cams[i], float(self.st.solve.focal[i])
        d = self.dist * 0.09
        x, y = info["width"] / 2 / f * d, info["height"] / 2 / f * d
        cs = np.array([[-x, y, -d], [x, y, -d], [x, -y, -d], [-x, -y, -d]]) @ m[:3, :3].T + m[:3, 3]
        o = np.repeat(m[None, :3, 3], 4, 0)
        p.setPen(QPen(theme.stage("accent"), 1.6))
        self._lines(p, o, cs)
        self._lines(p, cs, np.roll(cs, -1, 0))
        up = np.array([[-x * 0.3, y * 1.15, -d], [x * 0.3, y * 1.15, -d], [0, y * 1.5, -d]]) @ m[:3, :3].T + m[:3, 3]
        uv = self._project(up)[0]
        if np.isfinite(uv).all():
            p.setBrush(theme.stage("accent"))
            p.drawPolygon(QPolygonF([QPointF(*q) for q in uv]))

    # --- interaction -------------------------------------------------------
    def mousePressEvent(self, e) -> None:
        self.setFocus()
        if self.st.solve is None:
            return
        if self.picking and e.button() == Qt.LeftButton:
            m = np.flatnonzero(self.visible_points())
            uv, _ = self._project(self._xyz[m])
            d = np.hypot(uv[:, 0] - e.position().x(), uv[:, 1] - e.position().y())
            if len(d) and np.nanmin(d) < 14:
                i = int(m[int(np.nanargmin(d))])
                self.picks = [q for q in self.picks if q != i] if i in self.picks else [*self.picks, i]
                self.picked.emit(i)
                self.update()
                return
        self._drag = (e.position(), "pan" if e.button() != Qt.LeftButton or e.modifiers() & Qt.ShiftModifier else "orbit")

    def mouseMoveEvent(self, e) -> None:
        if not self._drag:
            self.setCursor(Qt.CrossCursor if self.picking else Qt.ArrowCursor)
            return
        d = e.position() - self._drag[0]
        self._drag = (e.position(), self._drag[1])
        if self.through_camera:
            return
        if self._drag[1] == "orbit":
            self.yaw -= d.x() * 0.008
            self.pitch = float(np.clip(self.pitch + d.y() * 0.008, -1.5, 1.5))
        else:
            r, _, f = self._view()
            self.target = self.target + (-d.x() * r[0] + d.y() * r[1]) * self.dist / f
        self.update()

    def mouseReleaseEvent(self, _) -> None:
        self._drag = None

    def wheelEvent(self, e) -> None:
        self.dist = float(np.clip(self.dist * 1.15 ** (-e.angleDelta().y() / 120), 1e-3, 1e6))
        self.update()

    def set_view(self, name: str) -> None:
        self.yaw, self.pitch = {"top": (-np.pi / 2, 1.5), "front": (-np.pi / 2, 0.0), "side": (0.0, 0.0),
                                "corner": (-0.9, 0.45)}[name]
        self.update()
