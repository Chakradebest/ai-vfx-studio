"""Footage viewer: exact frame display, overlays and direct manipulation tools."""

from __future__ import annotations

import threading

import cv2
import numpy as np
from PySide6.QtCore import QLineF, QObject, QPointF, QRectF, Qt, QThread, Signal, Slot
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

from studio.app import theme
from studio.app.state import Studio
from studio.compositing.matte import MaskFiles, finish, mask_size
from studio.media.images import read_gray
from studio.media.scrub import FrameServer

TRACK_TOOLS = ("select", "add")
MASK_TOOLS = ("click", "box", "brush", "erase")


def qimage(rgb: np.ndarray) -> QImage:
    rgb = np.ascontiguousarray(rgb)
    return QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.shape[1] * 3, QImage.Format_RGB888).copy()


class _Loader(QObject):
    """Decodes on its own thread. Only the newest request matters."""

    ready = Signal(int, object)
    failed = Signal(str)
    _wake = Signal()

    def __init__(self):
        super().__init__()
        self._lock = threading.Lock()
        self._want: int | None = None
        self._source = None
        self._server: FrameServer | None = None
        self._wake.connect(self._work, Qt.QueuedConnection)

    def set_source(self, info: dict | None, pts) -> None:
        with self._lock:
            self._source, self._want = (info, pts), None
            self._new = True
        self._wake.emit()  # releases the previous file even when no frame is requested

    def request(self, n: int) -> None:
        with self._lock:
            idle = self._want is None
            self._want = n
        if idle:
            self._wake.emit()

    @Slot()
    def _work(self) -> None:
        with self._lock:
            n, src, new = self._want, self._source, getattr(self, "_new", False)
            self._new = False
        if new and self._server:
            self._server.close()
            self._server = None
        if n is None or not src or not src[0]:
            with self._lock:
                self._want = None
            return
        try:
            if self._server is None:
                self._server = FrameServer(src[0], src[1], 1920, 768)
            img = self._server.get(n)
            self.ready.emit(n, img)
        except Exception as e:
            self.failed.emit(str(e))
        with self._lock:
            again = self._want != n
            if not again:
                self._want = None
        if again:
            self._wake.emit()

    @Slot()
    def close(self) -> None:
        if self._server:
            self._server.close()
            self._server = None


class Viewer(QWidget):
    trackHover = Signal(object)
    areaDrawn = Signal(str, list)  # tool, box in 0..1

    def __init__(self, st: Studio, parent=None):
        super().__init__(parent)
        self.st = st
        self.setMinimumSize(420, 260)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setAccessibleName("Footage viewer")
        self.mode = "media"  # media, tracking, masking, depth
        self.show_points = self.show_trails = True
        self.show_errors = False
        self.color_objects = True
        self.dots: dict | None = None  # colors of the solved points by what they lie on, from the 3D view
        self.bodies: list[dict] = []  # moving things, from the 3D view
        self.brush = 40
        self.depth_opacity = 1.0
        self.shown = -1
        self.img: QImage | None = None
        self.rgb: np.ndarray | None = None
        self.zoom, self.pan = 1.0, QPointF(0, 0)
        self._drag = None
        self._cursor: QPointF | None = None
        self._stroke: np.ndarray | None = None
        self._overlay: QImage | None = None
        self._box: QRectF | None = None
        self._region: list[QPointF] = []
        self._hover_suggestion = -1
        self._sugg: list[tuple[np.ndarray, dict]] = []
        self._proj = None
        self.error = ""
        self.prompts: list = []
        self._thread = QThread(self)
        self._loader = _Loader()
        self._loader.moveToThread(self._thread)
        self._loader.ready.connect(self._ready)
        self._loader.failed.connect(self._failed)
        self._thread.start()
        st.mediaChanged.connect(self._media)
        st.frameChanged.connect(self._frame)
        for s in (st.solveChanged, st.selectionChanged, st.rangeChanged):
            s.connect(self._geometry)
        st.layersChanged.connect(self._layers)
        st.masksChanged.connect(lambda *_: self._masks())
        st.depthChanged.connect(self._masks)
        st.toolChanged.connect(self._tool)

    def shutdown(self) -> None:
        self._thread.quit()
        self._thread.wait(2000)
        self._loader.close()

    # --- data --------------------------------------------------------------
    def _media(self) -> None:
        self.img = self.rgb = self._overlay = None
        self.shown, self.error = -1, ""
        self.zoom, self.pan = 1.0, QPointF(0, 0)
        info = None
        if self.st.media_ok():
            m = self.st.project.media
            info = dict(m, path=str(self.st.project.media_path()))
            px = m.get("proxy")
            if px and self.st.project.path(px["path"]).exists():
                info.update(path=str(self.st.project.path(px["path"])), kind="video", rotation=0, stream_index=0)
                self._loader.set_source(info, np.arange(px["frames"]) / 25.0)
            else:
                self._loader.set_source(info, self.st.pts)
            self._loader.request(self.st.frame)
        else:
            self._loader.set_source(None, None)
        self.update()

    def _frame(self, n: int) -> None:
        self.prompts = []
        self._loader.request(n)

    @Slot(int, object)
    def _ready(self, n: int, rgb: np.ndarray) -> None:
        self.rgb, self.img, self.shown, self.error = rgb, qimage(rgb), n, ""
        self._geometry()
        self._masks()

    @Slot(str)
    def _failed(self, msg: str) -> None:
        self.error = msg
        self.update()

    def set_mode(self, mode: str) -> None:
        self.mode = mode
        self._region, self._box = [], None
        self._masks()
        self._geometry()

    def _tool(self, t: str) -> None:
        self._region, self._box = [], None
        self.setCursor({"none": Qt.ArrowCursor, "brush": Qt.BlankCursor, "erase": Qt.BlankCursor}.get(t, Qt.CrossCursor))
        self.update()

    def _layers(self) -> None:
        self._sugg = [(read_gray(s["path"]), s) for s in self.st.suggestions]
        self._hover_suggestion = -1
        self.prompts = self.prompts if self.st.layer_id else []
        self._masks()

    def _geometry(self) -> None:
        """Cache what the tracking overlay needs for the shown frame."""
        self._proj = None
        st, n = self.st, self.shown
        if self.mode == "tracking" and st.tracks is not None and n >= 0:
            i = st.tracks.position(n)
            if abs(int(st.tracks.frames[i]) - n) <= st.tracks.meta["step"]:
                ids, xy = st.tracks.at(i)
                state = np.zeros(len(ids), int)  # 0 unsolved, 1 inlier, 2 outlier, 3 disabled
                err = np.full(len(ids), np.nan)
                proj = np.full((len(ids), 2), np.nan)
                if st.solve is not None and st.solve.meta.get("track_key") == st.tracks.folder.name:
                    k = np.searchsorted(st.solve.point_ids, ids)
                    k[k >= len(st.solve.point_ids)] = 0
                    has = st.solve.point_ids[k] == ids if len(st.solve.point_ids) else np.zeros(len(ids), bool)
                    j = st.solve.index(n)
                    if has.any():
                        uv, _ = st.solve.project(j, st.solve.xyz[k[has]])
                        proj[has] = uv
                        err[has] = np.linalg.norm(uv - xy[has], axis=1)
                    lim = 3 * max(1, st.project.media["width"] / 1920)
                    state = np.where(has & (err < lim), 1, 2)
                    state[~has & (st.tracks.lengths()[ids] < 8)] = 0
                off = st.project.data["track_edits"]
                if off.get("key") == st.tracks.folder.name and off["disabled"]:
                    state[np.isin(ids, off["disabled"])] = 3
                trails = []
                if self.show_trails:
                    prev_ids, prev_xy = ids, xy
                    for b in range(1, 11):
                        if i - b < 0:
                            break
                        qi, qx = st.tracks.at(i - b)
                        _, u, v = np.intersect1d(prev_ids, qi, assume_unique=True, return_indices=True)
                        trails.append((np.searchsorted(ids, prev_ids[u]), prev_xy[u], qx[v]))
                        prev_ids, prev_xy = qi, qx
                self._proj = {"ids": ids, "xy": xy, "state": state, "err": err, "proj": proj, "trails": trails}
        self.update()

    def _masks(self) -> None:
        """Build the colored overlay for masks or depth."""
        self._overlay = None
        st, n = self.st, self.shown
        if n < 0 or not st.project or not st.project.media:
            self.update()
            return
        if self.mode == "depth":
            self._depth_overlay(n)
            self.update()
            return
        if self.mode not in ("masking", "tracking"):
            self.update()
            return
        w, h = mask_size(st.project.media)
        s = min(1.0, 960 / w)
        ow, oh = round(w * s), round(h * s)
        out = np.zeros((oh, ow, 4), np.float32)
        for x in reversed(st.project.layers()):
            if not x.visible or (self.mode == "tracking" and not x.exclude_from_tracking):
                continue
            m = None
            if x.id == st.layer_id and self.mode == "masking":
                if self._stroke is not None:
                    m = self._stroke
                elif st.preview and st.preview["frame"] == n:
                    m = read_gray(st.preview["path"])
            if m is None:
                m = MaskFiles(st.project, x.id).read(n)
                if m is None:
                    continue
                if self._stroke is None:
                    m = finish(m, x, self.rgb if x.refine_edges else None, m.shape[1] / st.project.media["width"])
            a = cv2.resize(m, (ow, oh), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
            c = QColor(x.color)
            active = x.id == st.layer_id
            edge = np.clip((cv2.dilate(a, np.ones((3, 3), np.uint8)) - cv2.erode(a, np.ones((3, 3), np.uint8))) * 1.2, 0, 1)
            al = np.maximum(a * (0.42 if active else 0.24), edge * (1.0 if active else 0.6))[..., None]
            rgb = np.array([c.red(), c.green(), c.blue()], np.float32) * al
            out[..., :3] = out[..., :3] * (1 - al) + rgb
            out[..., 3:] = out[..., 3:] * (1 - al) + 255 * al
        if self.mode == "masking" and 0 <= self._hover_suggestion < len(self._sugg):
            a = cv2.resize(self._sugg[self._hover_suggestion][0], (ow, oh)).astype(np.float32)[..., None] / 255 * 0.5
            c = theme.stage("accent")
            out[..., :3] = out[..., :3] * (1 - a) + np.array([c.red(), c.green(), c.blue()]) * a
            out[..., 3:] = out[..., 3:] * (1 - a) + 255 * a
        buf = np.clip(out, 0, 255).astype(np.uint8)
        self._overlay = QImage(buf.data, ow, oh, ow * 4, QImage.Format_RGBA8888_Premultiplied).copy()
        self.update()

    def _depth_overlay(self, n: int) -> None:
        rel = self.st.project.data["depth"].get("active")
        if not rel:
            return
        f = self.st.project.path(rel, "pred", f"{n:06d}.npy")
        if not f.exists():
            return
        d = np.load(f).astype(np.float32)
        lo, hi = np.percentile(d, (1, 99))
        v = (np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)
        c = cv2.cvtColor(cv2.applyColorMap(v, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
        self._overlay = qimage(c)

    # --- geometry ----------------------------------------------------------
    def _rect(self) -> QRectF:
        """Where the image is drawn, in widget pixels."""
        if self.img is None:
            return QRectF()
        m = self.st.project.media
        w, h = m["width"] * m.get("pixel_aspect", 1.0), m["height"]
        s = min((self.width() - 12) / w, (self.height() - 12) / h) * self.zoom
        c = QPointF(self.width() / 2, self.height() / 2) + self.pan
        return QRectF(c.x() - w * s / 2, c.y() - h * s / 2, w * s, h * s)

    def _to_image(self, p: QPointF) -> tuple[float, float]:
        """Widget position to 0..1 image coordinates."""
        r = self._rect()
        return (p.x() - r.x()) / r.width(), (p.y() - r.y()) / r.height()

    def _to_widget(self, xy: np.ndarray) -> np.ndarray:
        r, m = self._rect(), self.st.project.media
        return np.asarray(xy, float) * [r.width() / m["width"], r.height() / m["height"]] + [r.x(), r.y()]

    def clear_area(self) -> None:
        self._box = None
        self.update()

    def fit(self) -> None:
        self.zoom, self.pan = 1.0, QPointF(0, 0)
        self.update()

    # --- painting ----------------------------------------------------------
    def paintEvent(self, _) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), theme.stage("well"))
        if self.img is None:
            text = self.error or ("Loading frame" if self.st.media_ok() else "")
            p.setPen(theme.stage("bad" if self.error else "text3"))
            p.setFont(theme.font(13))
            p.drawText(self.rect().adjusted(40, 0, -40, 0), Qt.AlignCenter | Qt.TextWordWrap, text)
            return
        r = self._rect()
        p.setRenderHint(QPainter.SmoothPixmapTransform, self.zoom < 4)
        p.drawImage(r, self.img)
        if self._overlay is not None:
            if self.mode == "depth":
                p.setOpacity(self.depth_opacity)
            p.drawImage(r, self._overlay)
            p.setOpacity(1)
        p.setRenderHint(QPainter.Antialiasing)
        if self.mode == "tracking":
            self._paint_regions(p)
            self._paint_tracks(p)
        if self.mode == "masking":
            self._paint_prompts(p)
        if self.mode == "scene":
            self._paint_scene(p)
        if self._box is not None:
            p.setPen(QPen(theme.stage("accent"), 1.5))
            p.setBrush(theme.stage("accent", 0.12))
            p.drawRect(self._box)
        if self.st.tool in ("brush", "erase") and self._cursor is not None:
            rad = self.brush / 2 * r.width() / self.st.project.media["width"]
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(QColor(0, 0, 0, 160), 3))
            p.drawEllipse(self._cursor, rad, rad)
            p.setPen(QPen(theme.stage("text"), 1.5, Qt.SolidLine if self.st.tool == "brush" else Qt.DashLine))
            p.drawEllipse(self._cursor, rad, rad)

    def _paint_scene(self, p: QPainter) -> None:
        """Every solved point in the color of the thing it lies on, and boxes around what moves."""
        st = self.st
        if st.solve is None or self.shown < 0 or not st.solve.frames[0] <= self.shown <= st.solve.frames[-1]:
            return
        i, m = st.solve.index(self.shown), st.project.media
        if self.dots is not None and self.show_points:
            uv, z = st.solve.project(i)
            q = np.nan_to_num(uv, nan=-1)
            ok = (z > 0) & (q >= 0).all(1) & (q[:, 0] < m["width"]) & (q[:, 1] < m["height"]) & self.dots["on"]
            # A point is only drawn while it is really seen, not through the wall in front of it.
            seen = self._tracked(self.shown)
            if seen is not None:
                ok &= seen
            xy, of = self._to_widget(uv[ok]), self.dots["of"][ok]
            for c in np.unique(of):
                pts = [QPointF(x, y) for x, y in xy[of == c]]
                p.setPen(QPen(QColor(0, 0, 0, 190), 7, Qt.SolidLine, Qt.RoundCap))
                p.drawPoints(pts)
                p.setPen(QPen(QColor(self.dots["colors"][c]), 5, Qt.SolidLine, Qt.RoundCap))
                p.drawPoints(pts)
        for b in self.bodies:
            k = np.searchsorted(b["frames"], self.shown)
            if k >= len(b["frames"]) or b["frames"][k] != self.shown:
                continue
            uv = self._to_widget(np.nan_to_num(st.solve.intrinsics(i).project_camera(b["solver"][k] @ st.solve.r[i].T + st.solve.t[i]), nan=-1e4))
            c = QColor(b["color"])
            for w, tone in ((3.6, QColor(0, 0, 0, 170)), (1.8, c)):
                p.setPen(QPen(tone, w))
                p.drawLines([QLineF(*uv[a], *uv[e]) for a, e in b["edges"]])
            top = uv[np.argmin(uv[:, 1])]
            p.setFont(theme.font(12, 600))
            box = p.fontMetrics().boundingRect(b["name"]).adjusted(-6, -3, 6, 3)
            box.moveCenter(QPointF(top[0], top[1] - 14).toPoint())
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(12, 12, 13, 200))
            p.drawRect(box)
            p.setPen(c.lighter(120))
            p.drawText(box, Qt.AlignCenter, b["name"])

    def _tracked(self, n: int) -> np.ndarray | None:
        """Which solved points were followed around this frame."""
        st = self.st
        if st.tracks is None or st.solve.meta.get("track_key") != st.tracks.folder.name:
            return None
        ids = st.tracks.at(st.tracks.position(n))[0]
        return np.isin(st.solve.point_ids, ids)

    def _paint_regions(self, p: QPainter) -> None:
        r = self._rect()
        for reg in self.st.project.data["exclude_regions"]:
            poly = QPolygonF([QPointF(r.x() + x * r.width(), r.y() + y * r.height()) for x, y in reg["polygon"]])
            path = QPainterPath()
            path.addPolygon(poly)
            path.closeSubpath()
            p.fillPath(path, QColor(0, 0, 0, 130))
            p.setPen(QPen(theme.stage("bad"), 1.5, Qt.DashLine))
            p.drawPath(path)
        if self._region:
            p.setPen(QPen(theme.stage("accent"), 1.5))
            pts = self._region + ([self._cursor] if self._cursor else [])
            p.drawPolyline(QPolygonF(pts))
            p.setBrush(theme.stage("accent"))
            for q in self._region:
                p.drawEllipse(q, 3, 3)

    def _paint_tracks(self, p: QPainter) -> None:
        d = self._proj
        if not d or not self.show_points:
            self._paint_user_points(p)
            return
        xy = self._to_widget(d["xy"])
        colors = {0: theme.stage("text3"), 1: theme.stage("good"), 2: theme.stage("warn"), 3: theme.stage("bad", 0.7)}
        groups = [(np.flatnonzero(d["state"] == s), c) for s, c in colors.items()]
        if self.color_objects and self.dots is not None and self.st.solve is not None:  # good points in the color of what they lie on
            ids = self.st.solve.point_ids
            k = np.minimum(np.searchsorted(ids, d["ids"]), max(0, len(ids) - 1))
            of = np.where((ids[k] == d["ids"]) & (d["state"] == 1), self.dots["of"][k], -1) if len(ids) else np.full(len(d["ids"]), -1)
            groups = [(np.flatnonzero((d["state"] == s) & (of < 0)), c) for s, c in colors.items()] + [(np.flatnonzero(of == q), QColor(self.dots["colors"][q])) for q in np.unique(of[of >= 0])]
        for m, c in groups:
            if not len(m):
                continue
            for age, (own, a, b) in enumerate(d["trails"]):
                ok = np.isin(own, m)
                if ok.any():
                    c2 = QColor(c)
                    c2.setAlphaF(max(0.08, 0.6 - 0.055 * age))
                    p.setPen(QPen(c2, 1.2))
                    a2, b2 = self._to_widget(a[ok]), self._to_widget(b[ok])
                    p.drawLines([QLineF(*u, *v) for u, v in zip(a2, b2)])
            p.setPen(QPen(QColor(0, 0, 0, 150), 5, Qt.SolidLine, Qt.RoundCap))
            pts = [QPointF(x, y) for x, y in xy[m]]
            p.drawPoints(pts)
            p.setPen(QPen(c, 3.6, Qt.SolidLine, Qt.RoundCap))
            p.drawPoints(pts)
        if self.show_errors:
            m = np.flatnonzero(np.isfinite(d["err"]))
            e = self._to_widget(d["proj"][m])
            p.setPen(QPen(theme.stage("bad"), 1.2))
            # Errors are fractions of a pixel, so they are drawn ten times longer.
            p.drawLines([QLineF(a[0], a[1], a[0] + 10 * (b[0] - a[0]), a[1] + 10 * (b[1] - a[1])) for a, b in zip(xy[m], e)])
        if self.st.selected:
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(theme.stage("accent"), 2))
            for i in np.flatnonzero(np.isin(d["ids"], list(self.st.selected))):
                p.drawEllipse(QPointF(*xy[i]), 7, 7)
        self._paint_user_points(p)

    def _paint_user_points(self, p: QPainter) -> None:
        for e in self.st.project.data["track_edits"]["added"]:
            f = self.st.project.path("cache", "points", f"{e['id']}.npz")
            if not f.exists():
                continue
            with np.load(f) as z:
                k = np.flatnonzero(z["frames"] == self.shown)
                q = z["xy"][k[0]] if len(k) else None
            if q is not None:
                a = QPointF(*self._to_widget(q))
                p.setPen(QPen(theme.stage("accent"), 2))
                p.drawLine(a + QPointF(-8, 0), a + QPointF(8, 0))
                p.drawLine(a + QPointF(0, -8), a + QPointF(0, 8))

    def _paint_prompts(self, p: QPainter) -> None:
        r = self._rect()
        for x, y, lab in self.prompts:
            c = QPointF(r.x() + x * r.width(), r.y() + y * r.height())
            p.setPen(QPen(theme.stage("on_ink"), 2))
            p.setBrush(theme.stage("good" if lab else "bad"))
            p.drawEllipse(c, 7, 7)
            p.drawLine(c + QPointF(-3, 0), c + QPointF(3, 0))
            if lab:
                p.drawLine(c + QPointF(0, -3), c + QPointF(0, 3))

    # --- interaction -------------------------------------------------------
    def wheelEvent(self, e) -> None:
        if self.img is None:
            return
        if self.st.tool in ("brush", "erase") and e.modifiers() & Qt.ControlModifier:
            self.set_brush(self.brush * (1.15 if e.angleDelta().y() > 0 else 1 / 1.15))
            return
        f = 1.2 ** (e.angleDelta().y() / 120)
        new = min(max(self.zoom * f, 0.2), 40)
        f = new / self.zoom
        c = QPointF(self.width() / 2, self.height() / 2)
        self.pan = (self.pan - (e.position() - c)) * f + (e.position() - c)
        self.zoom = new
        self.update()

    def set_brush(self, size: float) -> None:
        self.brush = float(min(max(size, 2), 2000))
        self.update()

    def mousePressEvent(self, e) -> None:
        self.setFocus()
        if self.img is None:
            return
        pos, t = e.position(), self.st.tool
        if e.button() == Qt.MiddleButton or (e.button() == Qt.LeftButton and (t == "none" or e.modifiers() & Qt.AltModifier)):
            self._drag = ("pan", pos, QPointF(self.pan))
            self.setCursor(Qt.ClosedHandCursor)
            return
        x, y = self._to_image(pos)
        inside = 0 <= x <= 1 and 0 <= y <= 1
        if self.mode == "tracking":
            if t == "select":
                self._drag = ("box", pos, bool(e.modifiers() & Qt.ShiftModifier))
            elif t == "add" and inside and e.button() == Qt.LeftButton:
                m = self.st.project.media
                self.st.checkpoint()
                self.st.run("track_point", {"frame": self.shown, "x": x * m["width"], "y": y * m["height"]})
            elif t == "region":
                if e.button() == Qt.RightButton:
                    self._finish_region()
                else:
                    self._region.append(pos)
                    self.update()
        elif self.mode == "scene" and t in ("fix", "moves") and e.button() == Qt.LeftButton:
            self._drag = ("area", pos, t)
        elif self.mode == "masking" and inside:
            if t == "click":
                k = self._suggestion_at(x, y)
                if self._sugg and k >= 0 and e.button() == Qt.LeftButton:
                    self._accept_suggestion(k)
                    return
                self._ensure_layer()
                self.prompts.append((x, y, 0 if e.button() == Qt.RightButton or e.modifiers() & Qt.ShiftModifier else 1))
                self._predict()
            elif t == "box":
                self._drag = ("mbox", pos, None)
            elif t in ("brush", "erase"):
                self._ensure_layer()
                self._begin_stroke(erase=(t == "erase") != (e.button() == Qt.RightButton), at=(x, y))

    def mouseMoveEvent(self, e) -> None:
        pos = e.position()
        self._cursor = pos
        if self._drag:
            kind, start, data = self._drag
            if kind == "pan":
                self.pan = data + (pos - start)
            elif kind in ("box", "mbox", "area"):
                self._box = QRectF(start, pos).normalized()
            elif kind == "stroke":
                self._extend_stroke(self._to_image(pos))
            self.update()
            return
        if self.mode == "tracking" and self.st.tool == "select" and self._proj:
            self.trackHover.emit(self._nearest(pos))
        if self.mode == "masking" and self._sugg and self.st.tool == "click":
            k = self._suggestion_at(*self._to_image(pos))
            if k != self._hover_suggestion:
                self._hover_suggestion = k
                self._masks()
        if self.st.tool in ("brush", "erase") or self._region:
            self.update()

    def mouseReleaseEvent(self, e) -> None:
        if not self._drag:
            return
        kind, start, data = self._drag
        self._drag = None
        box, self._box = self._box, None
        if kind == "pan":
            self._tool(self.st.tool) if not self._region else self.setCursor(Qt.CrossCursor)
        elif kind == "box" and self._proj:
            if box is None or max(box.width(), box.height()) < 4:
                n = self._nearest(e.position())
                self.st.select([n["id"]] if n else [], data)
            else:
                xy = self._to_widget(self._proj["xy"])
                m = (xy[:, 0] >= box.left()) & (xy[:, 0] <= box.right()) & (xy[:, 1] >= box.top()) & (xy[:, 1] <= box.bottom())
                self.st.select(self._proj["ids"][m], data)
        elif kind == "mbox" and box is not None and box.width() > 6 and box.height() > 6:
            a, b = self._to_image(box.topLeft()), self._to_image(box.bottomRight())
            self._ensure_layer()
            self.prompts = []
            self._predict([max(0, a[0]), max(0, a[1]), min(1, b[0]), min(1, b[1])])
        elif kind == "area" and box is not None and box.width() > 6 and box.height() > 6:
            a, b = self._to_image(box.topLeft()), self._to_image(box.bottomRight())
            q = [max(0.0, a[0]), max(0.0, a[1]), min(1.0, b[0]), min(1.0, b[1])]
            if q[2] > q[0] and q[3] > q[1]:
                self._box = box  # stays visible while it is worked on
                self.areaDrawn.emit(data, q)
        elif kind == "stroke":
            m, self._stroke = self._stroke, None
            self.st.commit_mask(self.shown, m)
        self.update()

    def mouseDoubleClickEvent(self, e) -> None:
        if self.st.tool == "region":
            self._finish_region()
        elif self.st.tool == "none":
            self.fit()

    def leaveEvent(self, _) -> None:
        self._cursor = None
        self.update()

    def keyPressEvent(self, e) -> None:
        if e.key() == Qt.Key_Escape:
            self._region, self.prompts = [], []
            if self.st.preview:
                self.st.preview = None
                self._masks()
            self.st.select([])
            self.update()
        elif e.key() in (Qt.Key_Return, Qt.Key_Enter) and self._region:
            self._finish_region()
        else:
            super().keyPressEvent(e)

    # --- tools -------------------------------------------------------------
    def _nearest(self, pos: QPointF) -> dict | None:
        d = self._proj
        if not d or not len(d["ids"]):
            return None
        xy = self._to_widget(d["xy"])
        q = np.hypot(xy[:, 0] - pos.x(), xy[:, 1] - pos.y())
        i = int(np.argmin(q))
        if q[i] > 12:
            return None
        return {"id": int(d["ids"][i]), "state": int(d["state"][i]), "error": float(d["err"][i]),
                "x": float(d["xy"][i][0]), "y": float(d["xy"][i][1])}

    def _finish_region(self) -> None:
        pts, self._region = self._region, []
        clean = [q for i, q in enumerate(pts) if i == 0 or (q - pts[i - 1]).manhattanLength() > 3]
        if len(clean) >= 3:
            import uuid
            self.st.checkpoint()
            self.st.project.data["exclude_regions"].append(
                {"id": uuid.uuid4().hex[:8], "polygon": [[min(max(v, 0), 1) for v in self._to_image(q)] for q in clean], "frames": None})
            self.st.save()
            self.st.rangeChanged.emit()
        self.update()

    def _ensure_layer(self) -> None:
        if not self.st.layer_id:
            self.st.checkpoint()
            self.st.layer_id = self.st.project.new_layer().id
            self.st.save()
            self.st.layersChanged.emit()

    def _predict(self, box=None) -> None:
        eng = self.st.project.data.get("mask_engine", "auto")
        self.st.run("mask_predict", {"layer": self.st.layer_id, "frame": self.shown, "points": [list(q) for q in self.prompts],
                                     "box": box, "engine": eng})
        self.update()

    def _suggestion_at(self, x: float, y: float) -> int:
        """Smallest suggested object under the cursor."""
        best, area = -1, 2.0
        for i, (m, s) in enumerate(self._sugg):
            h, w = m.shape
            if 0 <= x < 1 and 0 <= y < 1 and m[int(y * h), int(x * w)] > 127 and s["area"] < area:
                best, area = i, s["area"]
        return best

    def _accept_suggestion(self, k: int) -> None:
        m = self._sugg[k][0]
        self.st.checkpoint()
        x = self.st.project.new_layer()
        self.st.layer_id = x.id
        self.st.suggestions = [s for i, s in enumerate(self.st.suggestions) if i != k]
        self.st.commit_mask(self.shown, m)
        self.st.layersChanged.emit()

    def _begin_stroke(self, erase: bool, at) -> None:
        w, h = mask_size(self.st.project.media)
        if self.st.preview and self.st.preview["frame"] == self.shown:
            m = read_gray(self.st.preview["path"])
        else:
            m = MaskFiles(self.st.project, self.st.layer_id).read(self.shown)
        self._stroke = np.zeros((h, w), np.uint8) if m is None else cv2.resize(m, (w, h)) if m.shape != (h, w) else m.copy()
        self._erase, self._last = erase, at
        self._drag = ("stroke", None, None)
        self._extend_stroke(at)

    def _extend_stroke(self, at) -> None:
        h, w = self._stroke.shape
        t = max(1, int(round(self.brush * w / self.st.project.media["width"])))
        a, b = ((int(q[0] * w), int(q[1] * h)) for q in (self._last, at))
        cv2.line(self._stroke, a, b, 0 if self._erase else 255, t, cv2.LINE_AA)
        self._last = at
        self._masks()
