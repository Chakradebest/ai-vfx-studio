"""3D view of the solved scene: camera path, points, ground grid, the reconstructed model, and a map of it. Drawn on the CPU.

A NumPy projection of a few hundred thousand points takes some milliseconds and works on every machine, including remote sessions
without OpenGL. While the view turns, fewer points are drawn.
"""

from __future__ import annotations

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

from studio.app import theme
from studio.app.state import Studio
from studio.core.errors import StudioError
from studio.core.transforms import apply_similarity, cv_poses_to_blender
from studio.tracking.solver import UNSOLVED


class CloudView(QWidget):
    picked = Signal(int)
    showChanged = Signal()  # also when the footage is to be shown instead
    modelLoaded = Signal()
    objectClicked = Signal(str, bool)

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
        self.color_by = "objects"
        self.dots: dict | None = None  # what every solved point lies on, and its color
        self.bodies: list[dict] = []  # things that move
        self.picks: list[int] = []
        self.picking = False
        self._drag = None
        self._xyz = np.zeros((0, 3))
        self._id = self._cams = None
        self.show_as = "points"  # points, model, map
        self.model: dict | None = None  # {"meta", "xyz", "rgb", "owner", "photo", ...}
        self.chosen: set[str] = set()
        self.map_zoom, self.map_mid = 1.0, None
        self._press = None
        st.modelChanged.connect(lambda: self.load_model(True))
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
            self.load_model()
        self.update()

    # --- the reconstructed scene ---------------------------------------------
    def load_model(self, again: bool = False) -> None:
        """Read the model when it, or the place of the scene, has changed."""
        p = self.st.project
        rel = p.data.get("model", {}).get("active") if p else None
        key = (rel, (p.data["active_solve"], str(p.data["alignment"])) if p else "")
        if key == getattr(self, "_model_key", None) and not again:
            return
        fresh = rel != (getattr(self, "_model_key", None) or (None,))[0]
        self._model_key, self.model = key, None
        self.chosen = set()
        if rel and self.st.solve is not None and p.path(rel, "objects.json").exists():
            from studio.scene.build import load
            try:
                a, meta = load(p.path(rel), self.st.alignment)
                if meta["solve"] == p.data["active_solve"]:
                    self._prepare(a, meta)
            except (StudioError, OSError, KeyError, ValueError) as e:
                self.st.notice.emit("warning", "The scene model could not be read.", f"Build it again. {e}")
        if self.model is None and self.show_as not in ("points", "footage"):
            self.show_as = "points"
        elif self.model is not None and fresh:
            self.map_mid, self.map_zoom = None, 1.0
            if self.show_as != "footage":
                self.show_as = "model"
            self.frame_all()
        self._name_points()
        self._load_moves()
        self.modelLoaded.emit()
        self.showChanged.emit()
        self.update()

    def _name_points(self) -> None:
        """Dots take the color of the object they lie on: from the scene when it is built, before that from a first look after the solve."""
        from studio.scene.build import color_of
        s = self.st.solve
        self.dots = None
        if s is None or not len(s.xyz):
            return
        kinds: list[str] = []
        if self.model is not None:
            es = self.model["meta"]["objects"]
            name = {e["index"]: e["kind"] for e in es}
            of = self.model["of_points"]
            kinds = sorted({name[i] for i in np.unique(of) if i in name})
            table = np.full(max([*name, 0]) + 2, -1)
            for i, k in name.items():
                table[i] = kinds.index(k) if k in kinds else -1
            of = np.where(of >= 0, table[of], -1)
        elif (s.folder / "kinds.npy").exists():
            from studio.scene.objects import GROUPS
            g = np.load(s.folder / "kinds.npy")
            if len(g) != len(s.xyz):
                return
            used = np.unique(g[g >= 0])
            kinds = [GROUPS[i] for i in used]
            of = np.where(g >= 0, np.searchsorted(used, np.maximum(g, 0)), -1)
        else:
            return
        colors = [color_of(k) for k in kinds]
        rgb = np.array([QColor(c).getRgb()[:3] for c in colors] + [(150, 150, 155)], np.uint8)
        self.dots = {"of": of, "on": of >= 0, "kinds": kinds, "colors": colors, "rgb": rgb[of]}

    def _load_moves(self) -> None:
        from studio.motion.move import load
        from studio.scene.build import color_of
        self.bodies = []
        if self.st.solve is None:
            return
        back = np.linalg.inv(self.st.alignment)
        for d in self.st.moves:
            try:
                a = load(self.st.project, d, self.st.alignment)
            except (OSError, KeyError, ValueError) as e:
                self.st.notice.emit("warning", f"“{d['name']}” could not be read.", f"Mark it again. {e}")
                continue
            v, f = a["body_vertices"], a["body_faces"]
            n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
            side: dict[tuple, list] = {}
            for i, t in enumerate(f):
                for x, y in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
                    side.setdefault((min(x, y), max(x, y)), []).append(i)
            edges = [e for e, t in side.items() if len(t) < 2 or n[t[0]] @ n[t[1]] < 0.9]  # no diagonals on flat sides
            scene = np.einsum("nij,kj->nki", a["matrix"][:, :3, :3], v) + a["matrix"][:, None, :3, 3]
            pick = np.random.default_rng(0).permutation(len(a["vertices"]))[:30000]
            kind = d["name"].rstrip(" 0123456789").lower()
            self.bodies.append({"id": d["id"], "name": d["name"], "color": color_of(kind) if kind in ("car", "truck", "person") else "#FF3B3B", "frames": a["frames"], "edges": edges, "scene": scene,
                                "solver": apply_similarity(back, scene), "matrix": a["matrix"], "xyz": a["vertices"][pick], "rgb": a["rgb"][pick], "facts": d})

    def _prepare(self, a: dict, meta: dict) -> None:
        v, f = a["vertices"], a["faces"]
        owner = np.zeros(len(v), np.int32)
        owner[f.ravel()] = np.repeat(a["owner"], 3)
        rng = np.random.default_rng(0)
        pick = rng.permutation(len(v))[:520_000]
        from studio.scene.correct import nearest_objects
        self.model = {"meta": meta, "xyz": v[pick], "rgb": a["rgb"][pick], "owner": owner[pick], "of_points": nearest_objects(self._xyz, a, meta)}
        # Seen from above: the highest point of every cell, as a picture.
        lo, hi = (np.array(b)[:2] for b in meta["bounds"])
        lo, hi = np.minimum(lo, np.percentile(v[:, :2], 0.5, axis=0)), np.maximum(hi, np.percentile(v[:, :2], 99.5, axis=0))
        cell = max(float((hi - lo).max()) / 1300, 1.3 * meta["voxel"])
        n = np.ceil((hi - lo) / cell).astype(int) + 1
        q = ((v[:, :2] - lo) / cell).astype(int)
        ok = np.flatnonzero((q >= 0).all(1) & (q < n).all(1))
        ok = ok[np.argsort(v[ok, 2], kind="stable")]
        self.model.update(cells=q[ok], order=ok, all_rgb=a["rgb"], all_owner=owner, grid=(lo, cell, n), extent=(lo, hi))
        self._photo()

    def _photo(self) -> None:
        m = self.model
        lo, cell, n = m["grid"]
        shown = np.zeros(max([e["index"] for e in m["meta"]["objects"]], default=0) + 2, bool)
        shown[[e["index"] for e in m["meta"]["objects"] if not e["hidden"]]] = True
        on = shown[m["all_owner"][m["order"]]]
        q, j = m["cells"][on], m["order"][on]
        img = np.zeros((n[1], n[0], 4), np.uint8)
        img[q[:, 1], q[:, 0], :3] = m["all_rgb"][j]
        img[q[:, 1], q[:, 0], 3] = 255
        ids = np.full((n[1], n[0]), -1, np.int32)
        ids[q[:, 1], q[:, 0]] = m["all_owner"][j]
        k = np.ones((3, 3), np.uint8)
        for _ in range(2):  # small empty places between the points
            gap = img[..., 3] == 0
            grown = cv2.dilate(img, k)
            img[gap] = grown[gap]
        m["ids"] = np.where(ids < 0, cv2.dilate(ids.astype(np.float32), k).astype(np.int32), ids)[::-1]
        img = np.ascontiguousarray(img[::-1])
        m["photo"] = QImage(img.data, n[0], n[1], n[0] * 4, QImage.Format_RGBA8888).copy()
        m["shown"] = shown

    def set_show(self, what: str) -> None:
        if what not in ("points", "footage") and self.model is None:
            return
        self.show_as = what
        self.showChanged.emit()
        self.update()

    def set_chosen(self, ids: set[str]) -> None:
        self.chosen = ids
        self.update()

    def edit_object(self, oid: str, **change) -> None:
        """Rename or hide an object, on the screen and in the project."""
        from studio.storage.files import read_json, write_json
        f = self.st.project.path(self.st.project.data["model"]["active"], "objects.json")
        meta = read_json(f)
        for d in (meta, self.model["meta"]):
            next(e for e in d["objects"] if e["id"] == oid).update(change)
        write_json(f, meta)
        if "hidden" in change:
            self._photo()
        self.update()

    def frame_all(self) -> None:
        if self.show_as == "map":
            self.map_mid, self.map_zoom = None, 1.0
        if self.show_as == "model" and self.model is not None:
            lo, hi = np.percentile(self.model["xyz"], (4, 96), axis=0)
            self.target = (lo + hi) / 2
            self.dist = float(np.linalg.norm(hi - lo)) * 0.85 + 1e-3
        elif len(self._xyz):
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
        if self.show_as == "map" and self.model is not None:
            self._map(p)
            return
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
        (self._solid if self.show_as == "model" and self.model is not None else self._points)(p)
        self._moving(p)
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

    def _moving(self, p: QPainter) -> None:
        """Things that move, at their place on the current frame, and their way."""
        for b in self.bodies:
            c = QColor(b["color"])
            way = b["matrix"][:, :3, 3]
            p.setPen(QPen(c, 1.6, Qt.DotLine))
            k = max(1, len(way) // 200)
            self._lines(p, way[::k][:-1], way[::k][1:])
            i = int(np.clip(np.searchsorted(b["frames"], self.st.frame), 0, len(b["frames"]) - 1))
            if b["frames"][i] == self.st.frame and not self._drag and self.show_as == "model":
                m = b["matrix"][i]
                uv, z = self._project(b["xyz"] @ m[:3, :3].T + m[:3, 3])
                ok = np.isfinite(uv).all(1) & (np.nan_to_num(uv, nan=-1) >= 2).all(1) & (np.nan_to_num(uv) < [self.width() - 3, self.height() - 3]).all(1)
                o = np.flatnonzero(ok)[np.argsort(-z[ok])]
                q, buf = uv[o].astype(int), np.zeros((self.height(), self.width(), 4), np.uint8)
                for dy in range(-1, 2):
                    for dx in range(-1, 2):
                        buf[q[:, 1] + dy, q[:, 0] + dx, :3], buf[q[:, 1] + dy, q[:, 0] + dx, 3] = b["rgb"][o], 255
                p.drawImage(0, 0, QImage(buf.data, buf.shape[1], buf.shape[0], buf.shape[1] * 4, QImage.Format_RGBA8888))
            v = b["scene"][i]
            p.setPen(QPen(c, 1.8))
            self._lines(p, v[[e[0] for e in b["edges"]]], v[[e[1] for e in b["edges"]]])

    def visible_points(self) -> np.ndarray:
        return self.st.solve.conf >= self.min_conf

    def _solid(self, p: QPainter) -> None:
        """The model as dense points, nearest on top. Each point is as large as the space between the points at its distance."""
        m = self.model
        k = 70_000 if self._drag else len(m["xyz"])
        uv, z = self._project(m["xyz"][:k])
        on = m["owner"][:k]
        ok = np.isfinite(uv).all(1) & m["shown"][on]
        w, h = self.width(), self.height()
        q = np.nan_to_num(uv)
        ok &= (q[:, 0] >= 0) & (q[:, 1] >= 0) & (q[:, 0] < w) & (q[:, 1] < h)
        j = np.flatnonzero(ok)
        j = j[np.argsort(-z[j])]
        x, y, z = q[j, 0].astype(int), q[j, 1].astype(int), z[j]
        if self.color_by == "objects":
            table = np.zeros((len(m["shown"]) + 1, 3), np.float32)
            for e in m["meta"]["objects"]:
                c = QColor(e["color"])
                table[e["index"]] = c.red(), c.green(), c.blue()
            light = m["rgb"][j].astype(np.float32).mean(1, keepdims=True) / 255  # the color says what it is, the brightness keeps its shape visible
            c = np.clip(table[on[j]] * (0.45 + 0.85 * light), 0, 255).astype(np.uint8)
        else:
            c = m["rgb"][j].copy()
        sel = [e["index"] for e in m["meta"]["objects"] if e["id"] in self.chosen]
        if sel:
            hit = np.isin(on[j], sel)
            a = theme.stage("accent")
            c[hit] = (0.45 * c[hit] + 0.55 * np.array([a.red(), a.green(), a.blue()])).astype(np.uint8)
            c[~hit] = (c[~hit] * 0.55).astype(np.uint8)
        _, _, f = self._view()
        size = m["meta"]["voxel"] * np.sqrt(max(1.0, len(m["all_rgb"]) / k)) * 1.45
        rad = np.clip(f * size / np.maximum(z, 1e-6), 1, 7).astype(int)
        s = 4
        buf = np.zeros((h + 2 * 8, w + 2 * 8, s), np.uint8)
        self._ids = np.full((h + 16, w + 16), -1, np.int32)
        for d in np.unique(rad)[::1]:  # far points are small, near ones large, so going up in size also goes nearer
            g = np.flatnonzero(rad == d)
            for dy in range(-(d // 2), d - d // 2):
                for dx in range(-(d // 2), d - d // 2):
                    buf[y[g] + dy + 8, x[g] + dx + 8, :3] = c[g]
                    buf[y[g] + dy + 8, x[g] + dx + 8, 3] = 255
                    if not self._drag:
                        self._ids[y[g] + dy + 8, x[g] + dx + 8] = on[j[g]]
        for _ in range(2):  # close the small gaps between points, so surfaces look solid
            gap = buf[..., 3] == 0
            buf[gap] = cv2.dilate(buf, np.ones((3, 3), np.uint8))[gap]
            if not self._drag:
                near = cv2.dilate(self._ids.astype(np.float32), np.ones((3, 3), np.uint8))
                self._ids[gap] = near[gap].astype(np.int32)
        buf = np.ascontiguousarray(buf[8:-8, 8:-8])
        p.drawImage(0, 0, QImage(buf.data, w, h, w * 4, QImage.Format_RGBA8888))

    def _map_frame(self) -> tuple[float, np.ndarray]:
        """Screen pixels per scene unit, and the scene place in the middle of the screen."""
        lo, hi = self.model["extent"]
        s = min((self.width() - 30) / (hi[0] - lo[0]), (self.height() - 30) / (hi[1] - lo[1])) * self.map_zoom
        return s, (lo + hi) / 2 if self.map_mid is None else self.map_mid

    def _on_map(self, xy: np.ndarray) -> np.ndarray:
        s, mid = self._map_frame()
        q = (np.asarray(xy, float) - mid) * s
        return np.stack([self.width() / 2 + q[..., 0], self.height() / 2 - q[..., 1]], -1)

    def _map(self, p: QPainter) -> None:
        m, st = self.model, self.st
        lo, cell, n = m["grid"]
        s, _ = self._map_frame()
        a = self._on_map(np.array([lo[0], lo[1] + n[1] * cell]))
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        p.setOpacity(0.8 if self.color_by != "objects" else 0.35)
        p.drawImage(QRectF(a[0], a[1], n[0] * cell * s, n[1] * cell * s), m["photo"])
        p.setOpacity(1)
        labels = []
        for e in m["meta"]["objects"]:
            if e["hidden"] or not e["outline"]:
                continue
            on, c = e["id"] in self.chosen, QColor(e["color"])
            wide = e["kind"] in ("road", "grass", "ground", "pavement", "floor", "water", "tree", "rug", "hill")
            if on or not wide or self.color_by == "objects":
                path = QPainterPath()
                for o in e["outline"]:
                    path.addPolygon(QPolygonF([QPointF(*q) for q in self._on_map(np.array(o))]))
                    path.closeSubpath()
                fill = QColor(theme.stage("accent") if on else c)
                fill.setAlphaF(0.4 if on else 0.42 if self.color_by == "objects" else 0.16)
                p.setBrush(fill)
                p.setPen(QPen(theme.stage("accent") if on else c.lighter(135), 2 if on else 1.2))
                p.drawPath(path)
            labels.append((not on, wide, -e["area"], e))
        # camera path
        c = self._on_map(self._cams[:: max(1, len(self._cams) // 800), :2, 3])
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(QColor(0, 0, 0, 140), 3.5))
        p.drawPolyline(QPolygonF([QPointF(*q) for q in c]))
        p.setPen(QPen(theme.stage("text"), 1.6))
        p.drawPolyline(QPolygonF([QPointF(*q) for q in c]))
        i = st.solve.index(st.frame)
        at, d = self._on_map(self._cams[i, :2, 3]), -self._cams[i, :2, 2]
        t = np.arctan2(-d[1], d[0])
        p.setPen(QPen(QColor(0, 0, 0, 170), 1))
        p.setBrush(theme.stage("accent"))
        p.drawPolygon(QPolygonF([QPointF(at[0] + r * np.cos(t + o), at[1] + r * np.sin(t + o)) for r, o in ((13, 0), (8, 2.5), (8, -2.5))]))
        # names, the important ones first, never on top of each other
        p.setFont(theme.font(12, 500))
        taken: list[QRectF] = []
        fm = p.fontMetrics()
        for _, wide, _, e in sorted(labels, key=lambda q: q[:3]):
            q = self._on_map(np.array(e["center"][:2]))
            size = max(e["size"][:2]) * s
            on = e["id"] in self.chosen
            box = QRectF(q[0] - fm.horizontalAdvance(e["name"]) / 2 - 4, q[1] - 9, fm.horizontalAdvance(e["name"]) + 8, 18)
            if not on and (size < 26 or (wide and size < 150) or any(box.intersects(o) for o in taken)):
                continue
            taken.append(box)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(12, 12, 13, 175))
            p.drawRect(box)
            p.setPen(theme.stage("accent" if on else "text"))
            p.drawText(box, Qt.AlignCenter, e["name"])
        # scale
        u = "m" if st.project.data["scene"]["metric"] else "units"
        step = 10 ** np.floor(np.log10(150 / s))
        step = next(step * k for k in (5, 2, 1) if step * k * s < 190)
        y, x = self.height() - 20, 18
        p.setPen(QPen(theme.stage("text"), 2))
        p.drawLine(QPointF(x, y), QPointF(x + step * s, y))
        p.drawText(QPointF(x, y - 7), f"{step:g} {u}")

    def _points(self, p: QPainter) -> None:
        s = self.st.solve
        m = np.flatnonzero(self.visible_points())
        uv, z = self._project(self._xyz[m])
        ok = np.isfinite(uv).all(1)
        ok &= (np.nan_to_num(uv) >= 2).all(1) & (np.nan_to_num(uv) < [self.width() - 3, self.height() - 3]).all(1)
        m, uv, z = m[ok], uv[ok].astype(int), z[ok]
        if self.color_by == "objects" and self.dots is not None:
            c = self.dots["rgb"][m]
        elif self.color_by in ("footage", "objects"):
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
        self._press = e.position()
        self._drag = (e.position(), "pan" if self.show_as == "map" or e.button() != Qt.LeftButton or e.modifiers() & Qt.ShiftModifier else "orbit")

    def mouseMoveEvent(self, e) -> None:
        if not self._drag:
            self.setCursor(Qt.CrossCursor if self.picking else Qt.ArrowCursor)
            return
        d = e.position() - self._drag[0]
        self._drag = (e.position(), self._drag[1])
        if self.show_as == "map" and self.model is not None:
            s, mid = self._map_frame()
            self.map_mid = mid + np.array([-d.x(), d.y()]) / s
            self.update()
            return
        if self.through_camera:
            return
        if self._drag[1] == "orbit":
            self.yaw -= d.x() * 0.008
            self.pitch = float(np.clip(self.pitch + d.y() * 0.008, -1.5, 1.5))
        else:
            r, _, f = self._view()
            self.target = self.target + (-d.x() * r[0] + d.y() * r[1]) * self.dist / f
        self.update()

    def mouseReleaseEvent(self, e) -> None:
        was, self._drag = self._drag, None
        if was and self._press is not None and self.model is not None and self.show_as in ("model", "map") and (e.position() - self._press).manhattanLength() < 4:
            i = self._object_at(e.position().x(), e.position().y())
            oid = next((o["id"] for o in self.model["meta"]["objects"] if o["index"] == i), "")
            self.objectClicked.emit(oid, bool(e.modifiers() & (Qt.ControlModifier | Qt.ShiftModifier)))
        self.update()

    def _object_at(self, x: float, y: float) -> int:
        if self.show_as == "map":
            s, mid = self._map_frame()
            lo, cell, n = self.model["grid"]
            q = mid + np.array([x - self.width() / 2, self.height() / 2 - y]) / s
            c, r = ((q - lo) / cell).astype(int)
            return int(self.model["ids"][n[1] - 1 - r, c]) if 0 <= c < n[0] and 0 <= r < n[1] else -1
        ids = getattr(self, "_ids", None)
        return int(ids[int(y) + 8, int(x) + 8]) if ids is not None and 0 <= y < self.height() and 0 <= x < self.width() and ids.shape[0] == self.height() + 16 else -1

    def wheelEvent(self, e) -> None:
        if self.show_as == "map" and self.model is not None:
            s, mid = self._map_frame()
            off = np.array([e.position().x() - self.width() / 2, self.height() / 2 - e.position().y()])
            k = float(np.clip(1.2 ** (e.angleDelta().y() / 120), 0.2 / self.map_zoom, 60 / self.map_zoom))
            self.map_mid = mid + off / s - off / (s * k)  # the place under the mouse stays there
            self.map_zoom *= k
            self.update()
            return
        self.dist = float(np.clip(self.dist * 1.15 ** (-e.angleDelta().y() / 120), 1e-3, 1e6))
        self.update()

    def set_view(self, name: str) -> None:
        if self.show_as == "map":
            self.set_show("model")
        self.yaw, self.pitch = {"top": (-np.pi / 2, 1.5), "front": (-np.pi / 2, 0.0), "side": (0.0, 0.0),
                                "corner": (-0.9, 0.45)}[name]
        self.update()
