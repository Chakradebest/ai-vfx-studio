"""Inspector panels of the workspaces."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from PySide6.QtCore import QSize, Qt, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QIcon, QPixmap
from PySide6.QtWidgets import (
    QButtonGroup,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QMessageBox,
    QTableWidget,
    QTableWidgetItem,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from studio import edition
from studio.ai.models import MODELS, is_installed
from studio.ai.runtime import describe
from studio.app import theme
from studio.app.state import JOB_TITLES, Studio
from studio.app.widgets import (
    Panel,
    button,
    check,
    clear,
    combo,
    field,
    label,
    number,
    row,
    seconds,
    set_role,
    slider,
    tool,
)
from studio.compositing.matte import MaskFiles
from studio.core.errors import StudioError
from studio.gpu.monitor import hardware, usage
from studio.reconstruction.alignment import rotate_z, set_distance, set_ground, set_origin
from studio.tracking.solver import UNSOLVED


def many(kind: str) -> str:
    return kind + ("es" if kind.endswith(("s", "sh", "ch", "x")) else "s")


PARTS = ("ground", "road", "grass", "pavement", "water", "floor", "ceiling", "fence", "stairs", "glass", "food", "apparel")  # words without a plural here
NO_NVIDIA = ("Apple graphics are used for video decoding and AI. Tracking runs on the processor." if sys.platform == "darwin" else
             "No NVIDIA graphics card. Tracking runs on the processor. AI uses any other graphics card that is fast enough.")


class Tools(QWidget):
    """Exclusive tool buttons bound to Studio.tool."""

    def __init__(self, st: Studio, items: list[tuple[str, str, str]]):
        super().__init__()
        h = QHBoxLayout(self)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(2)
        self.group = QButtonGroup(self)
        self.buttons = {}
        for key, icon, tip in items:
            b = tool(icon, tip, checkable=True, size=16)
            b.setFixedSize(30, 26)
            b.clicked.connect(lambda _=False, k=key: st.set_tool(k))
            self.group.addButton(b)
            self.buttons[key] = b
            h.addWidget(b)
        st.toolChanged.connect(self._sync)

    def _sync(self, t: str) -> None:
        if t in self.buttons:
            self.buttons[t].setChecked(True)


class ViewTools(QWidget):
    """What the 3D view shows, and from where."""

    def __init__(self, cloud):
        super().__init__()
        self.cloud = cloud
        h = QHBoxLayout(self)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(2)
        self.group = QButtonGroup(self)
        self.buttons = {}
        for key, text, tip in (("footage", "Footage", "The footage, with every dot in the color of what it lies on"), ("points", "Points", "The camera path and the tracked points"), ("model", "3D model", "The reconstructed scene"), ("map", "Map", "Everything from above, with names")):
            b = button(text, lambda k=key: cloud.set_show(k), "chip", tip=tip)
            b.setCheckable(True)
            b.setChecked(key == "points")
            self.group.addButton(b)
            self.buttons[key] = b
            h.addWidget(b)
        h.addSpacing(12)
        self.sides = [button(n.capitalize(), lambda n=n: cloud.set_view(n), "quiet", tip=f"Look from the {n}") for n in ("corner", "top", "front", "side")]
        for b in self.sides:
            h.addWidget(b)
        cloud.showChanged.connect(self._sync)
        self._sync()

    def _sync(self) -> None:
        have = self.cloud.model is not None
        self.buttons["model"].setEnabled(have)
        self.buttons["map"].setEnabled(have)
        self.buttons[self.cloud.show_as].setChecked(True)
        for b in self.sides:
            b.setVisible(self.cloud.show_as != "footage")


def _table(rows: list[tuple[str, str]]) -> str:
    return "<table cellspacing=0 cellpadding=2>" + "".join(
        f"<tr><td style='color:{theme.T['text3']};padding-right:12px'>{a}</td><td style='color:{theme.T['text']}'>{b}</td></tr>" for a, b in rows) + "</table>"


def _detected(m: dict) -> list[tuple[str, str | None]]:
    """What the app found out about the camera on its own."""
    d = m.get("detected") or {}
    lens, fl = d.get("lens"), d.get("flight")
    ex = [f"f/{d['aperture']:g}" if d.get("aperture") else "", f"1/{d['shutter']:.0f} s" if d.get("shutter") else "", f"ISO {d['iso']:.0f}" if d.get("iso") else ""]
    return [("Lens, from the picture", f"about {lens['focal_px'] * 36 / m['width']:.0f} mm (full-frame equivalent)" if lens else None),
            ("Exposure", ", ".join(x for x in ex if x) or None),
            ("Flight record", f"{fl['path_m']:.0f} m flown, {fl['height_m']:.0f} m high. Gives the scene its real size" if fl else None)]


# ------------------------------------------------------------------ media
class MediaPanel(Panel):
    def __init__(self, st: Studio, win):
        super().__init__()
        self.st = st
        self.title = label("", "section", wrap=True)
        self.facts = label("", "label", wrap=True, select=True)
        self.facts.setTextFormat(Qt.RichText)
        self.add(self.title, self.facts)
        self.replace = button("Replace footage", win.import_dialog, icon="film", tip="Import other footage into this project")
        self.relink = button("Relink footage", win.relink, icon="link", tip="Choose the new location of the same file")
        self.add(row(self.replace, self.relink, None))
        self.shots_box = self.section("Shots")
        self.shots = QListWidget()
        self.shots.setMaximumHeight(120)
        self.shots.itemDoubleClicked.connect(lambda i: win.open_project(Path(i.data(Qt.UserRole))))
        self.b_shots = button("Track every shot", lambda: st.run("track_shots", {}), "primary", "film", tip="Match the camera of every shot of this video separately")
        self.shots_note = label("", "hint", wrap=True)
        self.add(self.shots, row(self.b_shots, None), self.shots_note)
        self.section("Proxy", False)
        self.proxy = label("", "hint", wrap=True)
        self.size = combo([("960", "960 px"), ("1280", "1280 px"), ("1920", "1920 px")], lambda v: None, "1280")
        self.make = button("Make proxy", lambda: st.run("make_proxy", {"long_side": int(self.size.currentData())}))
        self.drop = button("Remove proxy", self._remove, "quiet")
        self.add(self.proxy, field("Size", self.size), row(self.make, self.drop, None))
        self.section("Range")
        self.range = label("", "label")
        self.add(self.range, label("Drag the handles in the timeline, or press I and O at the current frame.", "hint", wrap=True),
                 row(button("Use whole clip", lambda: st.set_range(0, st.frame_count - 1), "quiet"), None))
        for s in (st.mediaChanged, st.rangeChanged, st.projectChanged):
            s.connect(self.refresh)
        st.jobChanged.connect(lambda j: self.refresh())

    def refresh(self) -> None:
        p = self.st.project
        m = p.media if p else None
        self.body.setEnabled(bool(p))
        if not m:
            self.title.setText("No footage")
            self.facts.setText("")
            return
        self.title.setText(Path(m["path"]).name)
        rows = [("Resolution", f"{m['width']} × {m['height']}"), ("Frame rate", f"{m['fps']:.3f}".rstrip("0").rstrip(".") + " fps"
                 + (", variable" if m["vfr"] else "")), ("Frames", f"{m['frame_count']:,}"), ("Duration", f"{m['duration']:.2f} s"),
                ("Codec", " ".join(str(x) for x in (m["codec"], m["profile"], m["pix_fmt"]) if x)),
                ("Color", ", ".join(dict.fromkeys(str(v) for v in m["color"].values() if v)) or "Not stated"),
                ("Rotation", f"{m['rotation']}°" if m["rotation"] else None), ("Time base", m["time_base"]), ("Timecode", m["timecode"]),
                ("Camera", " ".join(x for x in (m["camera_make"], m["camera_model"]) if x)), ("Lens", m["lens_model"]),
                ("Focal length", f"{m['focal_35mm']:g} mm (full-frame equivalent)" if m["focal_35mm"] else
                 f"{m['focal_mm']:g} mm" if m["focal_mm"] else None),
                *_detected(m),
                ("Size", f"{m['size'] / 1e9:.2f} GB" if m["size"] > 1e9 else f"{m['size'] / 1e6:.1f} MB")]
        esc = lambda s: str(s).replace("&", "&amp;").replace("<", "&lt;")  # noqa: E731
        self.facts.setText("<table cellspacing=0 cellpadding=2>" + "".join(
            f"<tr><td style='color:{theme.T['text3']};padding-right:14px'>{a}</td><td style='color:{theme.T['text']}'>{esc(b)}</td></tr>"
            for a, b in rows if b) + "</table>")
        ok, busy, px = self.st.media_ok(), self.st.busy, m.get("proxy")
        self.relink.setVisible(not ok)
        self.make.setEnabled(ok and not busy)
        self.replace.setEnabled(not busy)
        self.drop.setVisible(bool(px))
        self.proxy.setText(f"{px['width']} × {px['height']}, used for playback. Tracking and export always use the original." if px else
                           "A proxy makes scrubbing 4K and high frame rate footage smooth. Tracking and export always use the original.")
        self._shots(p, ok and not busy)
        a, b = p.frame_range
        self.range.setText(f"Frames {a} to {b}, {b - a + 1:,} in total")

    def _shots(self, p, free: bool) -> None:
        from studio.jobs.shots import all_of, cuts_of
        from studio.storage.project import Project
        every = all_of(p)
        n = len(cuts_of(p)) if len(every) == 1 and not p.data.get("shot") else 0
        self.shots_box.setVisible(len(every) > 1 or n > 1)
        self.shots.setVisible(len(every) > 1)
        self.b_shots.setVisible(n > 1)
        self.b_shots.setEnabled(free)
        self.shots_note.setText("Double-click a shot to open it. What you do in one shot stays out of the others." if len(every) > 1 else
                                f"This video has {n} shots. Each needs a camera of its own.")
        self.shots.clear()
        for i, d in enumerate(every, 1) if len(every) > 1 else []:
            q = Project.open(d)
            a, b = q.frame_range
            it = QListWidgetItem(theme.icon("check" if q.data["active_solve"] else "circle-alert", "good" if q.data["active_solve"] else "warn"), f"Shot {i}, frames {a} to {b}")
            it.setData(Qt.UserRole, str(d))
            self.shots.addItem(it)
            if d == p.root:
                self.shots.setCurrentItem(it)

    def _remove(self) -> None:
        px = self.st.project.media.get("proxy")
        self.st.project.media["proxy"] = None
        self.st.save()
        self.st.mediaChanged.emit()
        try:
            self.st.project.path(px["path"]).unlink(missing_ok=True)
        except OSError:
            self.st.notice.emit("warning", "The proxy file is still in use and was left on disk.", "")


# ------------------------------------------------------------------ tracking
class TrackingPanel(Panel):
    def __init__(self, st: Studio, viewer):
        super().__init__()
        self.st, self.viewer = st, viewer
        self.go = button("Track and solve", lambda: st.run("solve"), "primary", "crosshair")
        self.auto = button("Track, solve and estimate depth", lambda: st.run("auto"), tip="Runs everything that needs no input")
        self.add(self.go, self.auto)

        self.result = label("", "label", wrap=True)
        self.result.setTextFormat(Qt.RichText)
        self.verdict = label("", "section")
        self.section("Result")
        self.add(self.verdict, self.result)

        self.section("Tracking")
        t = lambda k, v: self._set("tracking", k, v)  # noqa: E731
        self.preset = combo([("preview", "Preview: fastest"), ("balanced", "Balanced"), ("high", "High quality: difficult shots")],
                            lambda v: self._preset(v))
        self.enhance = check("Enhance contrast", lambda v: t("enhance", v), tip="Helps with fog, dark or low-texture footage")
        self.add(field("Quality", self.preset), self.enhance)

        self.section("Camera")
        self.cam_facts = label("", "label", wrap=True)
        self.cam_facts.setTextFormat(Qt.RichText)
        self.by_hand = check("Set the camera by hand", self._by_hand, tip="Only needed when you know the lens better than the app")
        self.add(self.cam_facts, self.by_hand)
        self.hand = QWidget()
        hv = QVBoxLayout(self.hand)
        hv.setContentsMargins(0, 4, 0, 0)
        hv.setSpacing(6)
        c = lambda k, v: self._set("camera", k, v)  # noqa: E731
        self.mode = combo([("auto", "Estimate"), ("approx", "Roughly known"), ("fixed", "Known exactly"), ("zoom", "Zooms during the shot")],
                          lambda v: (c("mode", v), self.refresh()))
        self.focal = number(35, 0, 2000, lambda v: c("focal_mm", v or None), " mm")
        self.focal.setSpecialValueText("Not set")
        self.sensor = number(36, 1, 100, lambda v: c("sensor_width_mm", v), " mm", 2)
        self.sensors = combo([("", "Sensor preset"), ("36", "Full frame, 36 mm"), ("24.89", "Super 35, 24.89 mm"), ("23.5", "APS-C, 23.5 mm"),
                              ("22.3", "APS-C Canon, 22.3 mm"), ("17.3", "Micro Four Thirds, 17.3 mm"), ("13.2", "1 inch, 13.2 mm"),
                              ("9.8", "Phone main camera, 9.8 mm")], lambda v: v and self.sensor.setValue(float(v)))
        self.dist = combo([("auto", "Estimate"), ("none", "None"), ("full", "Strong, two terms")], lambda v: c("distortion", v))
        self.shutter = combo([("auto", "Fit the picture"), ("path", "True camera path"), ("off", "Ignore")], lambda v: c("rolling_shutter", v))
        self.shutter.setToolTip("Phones and most cameras read the picture row by row, which bends fast movement.\n"
                                "Fit the picture: 3D objects stick best to the footage. True camera path: smoother and more exact in space.")
        self.profile = combo([("", "None")], self._profile)
        self.save_lens = button("Save lens from this solve", self._save_lens, "quiet", tip="Reuse this focal length and distortion for other shots with the same lens")
        self.drop_lens = tool("trash-2", "Delete lens profile", self._drop_lens)
        for w in (field("Lens profile", row(self.profile, self.drop_lens, stretch=0), "A lens measured in an earlier shot"),
                 field("Focal length", self.mode), field("Value", self.focal), field("Sensor width", self.sensor), self.sensors,
                 field("Distortion", self.dist), field("Rolling shutter", self.shutter), row(self.save_lens, None)):
            hv.addWidget(w)
        self.add(self.hand)
        self.hand.hide()

        self.adv_btn = button("Advanced", self._toggle, "quiet", "chevron-right")
        self.add(row(self.adv_btn, None))
        self.adv = QWidget()
        v = QVBoxLayout(self.adv)
        v.setContentsMargins(0, 0, 0, 0)
        self.points = number(0, 0, 6000, lambda x: t("max_points", int(x) or None), "", 0, 100)
        self.points.setSpecialValueText("From quality")
        self.res = combo([("", "From quality"), ("960", "960 px"), ("1280", "1280 px"), ("1920", "1920 px"), ("2560", "2560 px")],
                         lambda x: t("long_side", int(x) if x else None))
        self.rate = number(0, 0, 480, lambda x: t("track_fps", x or None), " fps", 0, 10)
        self.rate.setSpecialValueText("From quality")
        self.device = combo([("auto", "Automatic"), ("hybrid", "CPU and GPU"), ("cuda", "GPU only"), ("cpu", "CPU only")], lambda x: t("device", x))
        self.pp = check("Refine lens center", lambda x: c("refine_principal_point", x),
                        tip="Only for cropped or shifted footage. Needs strong camera movement")
        for w in (field("Points", self.points, "Points followed at the same time"), field("Analysis size", self.res),
                  field("Tracked rate", self.rate, "High frame rate clips are tracked near this rate and interpolated between, then checked"),
                  field("Processor", self.device), self.pp,
                  row(button("Track again from scratch", lambda: st.run("solve", {"fresh": True}), "quiet"), None)):
            v.addWidget(w)
        self.adv.setVisible(False)
        self.add(self.adv)

        self.section("Excluded areas", False)
        self.areas = label("", "hint", wrap=True)
        self.clear_areas = button("Remove all areas", self._clear_areas, "quiet")
        self.add(self.areas, row(self.clear_areas, None))

        self.section("Selected points", False)
        self.sel = label("", "hint", wrap=True)
        self.disable = button("Disable", lambda: self._disable(True), tip="Leave these points out of the next solve  Del")
        self.enable = button("Enable", lambda: self._disable(False))
        self.unreliable = button("Select unreliable", self._select_bad, "quiet", tip="Points that disagree with the camera on this frame")
        self.rm_user = button("Remove my points", self._remove_user, "quiet")
        self.add(self.sel, row(self.disable, self.enable, None), row(self.unreliable, self.rm_user, None))

        self.section("Show", False)
        self.add(check("Points", lambda x: self._show("show_points", x), True), check("Trails", lambda x: self._show("show_trails", x), True),
                 check("Errors, enlarged 10 times", lambda x: self._show("show_errors", x)))

        self.section("Solves", True)
        self.solves = QListWidget()
        self.solves.setFixedHeight(150)
        self.solves.setContextMenuPolicy(Qt.CustomContextMenu)
        self.solves.customContextMenuRequested.connect(self._menu)
        self.solves.itemActivated.connect(lambda i: st.use_solve(i.data(Qt.UserRole)))
        self.add(self.solves, row(button("Use selected solve", self._use, "quiet"), None))
        for s in (st.solveChanged, st.projectChanged, st.rangeChanged, st.selectionChanged, st.mediaChanged, st.layersChanged):
            s.connect(self.refresh)
        st.jobChanged.connect(lambda j: self._busy())
        viewer.trackHover.connect(self._hover)

    def _set(self, group: str, key: str, value) -> None:
        if self.st.project:
            d = self.st.project.data[group]
            if value is None:
                d.pop(key, None)
            else:
                d[key] = value
            self.st.save()

    def _profile(self, name: str) -> None:
        from studio.calibration import profiles
        self.st.checkpoint()
        profiles.apply(self.st.project.data["camera"], name or None)
        self.st.save()
        self.refresh()

    def _save_lens(self) -> None:
        from studio.calibration import profiles
        name, ok = QInputDialog.getText(self, "Save lens", "Name, for example the camera, lens and zoom")
        if ok and name.strip():
            profiles.save(name.strip()[:60], self.st.solve.k, self.st.project.data["camera"]["sensor_width_mm"])
            self.refresh()

    def _drop_lens(self) -> None:
        from studio.calibration import profiles
        name = self.profile.currentData()
        if name and QMessageBox.question(self, "Delete lens profile", f"Delete “{name}”? Solves that used it stay as they are.") == QMessageBox.Yes:
            profiles.remove(name)
            self._profile("")

    def _preset(self, v: str) -> None:
        self.st.project.data["tracking"] = {"preset": v, **{k: x for k, x in self.st.project.data["tracking"].items() if k in ("enhance", "device")}}
        self.st.save()
        self.refresh()

    def _by_hand(self, on: bool) -> None:
        self.hand.setVisible(on)
        if not on and self.st.project:
            c = self.st.project.data["camera"]
            if c["mode"] != "auto" or c.get("profile") or c["distortion"] != "auto" or c.get("rolling_shutter", "auto") != "auto":
                from studio.calibration import profiles
                self.st.checkpoint()
                profiles.apply(c, None)
                c.update(mode="auto", distortion="auto", rolling_shutter="auto", focal_mm=None)
                self.st.save()
                self.refresh()

    def _camera_facts(self) -> None:
        """The camera as the app understands it: measured by the solve, otherwise what the file or the picture says."""
        m, s, c = self.st.project.media, self.st.solve, self.st.project.data["camera"]
        if not m:
            self.cam_facts.setText("")
            return
        given = c["mode"] != "auto" or bool(c.get("profile"))
        rows = []
        if s is not None:
            sw = c["sensor_width_mm"]
            mm = s.focal * sw / m["width"]
            unc = s.meta["focal_uncertainty"]
            how = "set by you" if s.meta["focal_confidence"] == "given" else f"measured, ±{100 * unc:.1f}%" if unc and s.meta["focal_confidence"] != "unknown" else "estimated"
            rows = [("Lens", (f"{mm[0]:.1f} mm" if np.ptp(mm) < 1e-6 else f"{mm[0]:.1f} to {mm[-1]:.1f} mm, zooming") + f", {how}"),
                    ("Distortion", f"{s.k.max_distortion_px():.1f} px at the edge, corrected" if s.k.has_distortion else "None"),
                    ("Rolling shutter", f"{abs(s.meta['metrics']['readout']):.0%} of a frame, corrected" if s.meta["metrics"].get("readout") else "Not noticeable")]
        elif m.get("focal_35mm"):
            rows = [("Lens", f"{m['focal_35mm']:g} mm, stated in the file")]
        elif (m.get("detected") or {}).get("lens"):
            rows = [("Lens", f"about {m['detected']['lens']['focal_px'] * 36 / m['width']:.0f} mm, recognized. Measured exactly when you solve")]
        rows += [(a, b) for a, b in _detected(m)[1:] if b]
        self.cam_facts.setText(_table(rows) if rows else "The lens, its distortion and the rolling shutter are measured when you press Track and solve.")
        if given and not self.by_hand.isChecked():
            self.by_hand.setChecked(True)

    def _toggle(self) -> None:
        on = not self.adv.isVisible()
        self.adv.setVisible(on)
        theme.set_icon(self.adv_btn, "chevron-down" if on else "chevron-right")

    def _show(self, k: str, v: bool) -> None:
        setattr(self.viewer, k, v)
        self.viewer._geometry()

    def _busy(self) -> None:
        ok = self.st.media_ok() and not self.st.busy
        self.go.setEnabled(ok)
        self.auto.setEnabled(ok)

    def refresh(self) -> None:
        st = self.st
        self.body.setEnabled(bool(st.project and st.project.media))
        self._busy()
        if not st.project:
            return
        d = st.project.data
        t, c = d["tracking"], d["camera"]
        for w, v in ((self.preset, t.get("preset")), (self.res, str(t.get("long_side") or "")), (self.device, t.get("device", "auto")),
                     (self.mode, c["mode"]), (self.dist, c["distortion"]), (self.shutter, c.get("rolling_shutter", "auto"))):
            w.setCurrentIndex(max(0, w.findData(v)))
        for w, v in ((self.focal, c.get("focal_mm") or 0), (self.sensor, c.get("sensor_width_mm") or 36), (self.points, t.get("max_points") or 0),
                     (self.rate, t.get("track_fps") or 0)):
            w.blockSignals(True)
            w.setValue(v)
            w.blockSignals(False)
        for w, v in ((self.enhance, t.get("enhance", False)), (self.pp, c.get("refine_principal_point", False))):
            w.blockSignals(True)
            w.setChecked(bool(v))
            w.blockSignals(False)
        from studio.calibration import profiles
        known, name = profiles.load(), c.get("profile") or ""
        self.profile.clear()
        self.profile.addItem("None", "")
        for n in sorted(set(known) | ({name} if name else set())):
            self.profile.addItem(n, n)
        self.profile.setCurrentIndex(max(0, self.profile.findData(name)))
        self.drop_lens.setEnabled(name in known)
        for w in (self.mode, self.focal, self.sensor, self.sensors, self.dist):
            w.setEnabled(not name)  # the profile decides these
        self.save_lens.setEnabled(st.solve is not None and st.solve.meta["kind"] in ("free", "tripod") and st.solve.meta["focal_confidence"] in ("high", "medium"))
        self.focal.setEnabled(c["mode"] != "auto" and not name)
        self._result()
        self._camera_facts()
        n, lay = len(d["exclude_regions"]), [x.name for x in st.project.layers() if x.exclude_from_tracking]
        self.areas.setText(("No areas. " if not n else f"{n} drawn. ") + (f"Masks: {', '.join(lay)}. " if lay else "") +
                           "Draw around moving people, cars or screens with the area tool, or exclude a mask layer in Masking.")
        self.clear_areas.setVisible(bool(n))
        self._hover(None)
        self.rm_user.setVisible(bool(d["track_edits"]["added"]))
        self.solves.clear()
        for s in reversed(d["solves"]):
            m = s["metrics"]
            name = s["label"] or time.strftime("%H:%M", time.localtime(s["created"]))
            i = QListWidgetItem(f"{name}   {m['rms_px']:.2f} px   {s['focal_px'] * c['sensor_width_mm'] / st.project.media['width']:.1f} mm   {m['quality']}")
            i.setData(Qt.UserRole, s["id"])
            i.setToolTip(f"{m['points']} points, {m['solved_ratio']:.0%} of frames, {s['settings']['focal_mode']} focal length, {s['seconds']:.0f} s")
            if s["id"] == d["active_solve"]:
                i.setIcon(theme.icon("check", "good"))
            self.solves.addItem(i)

    def _result(self) -> None:
        s = self.st.solve
        if s is None:
            self.verdict.setText("Not solved yet")
            set_role(self.verdict, "section")
            self.result.setText("")
            return
        m, meta = s.meta["metrics"], s.meta
        self.verdict.setText({"good": "Good solve", "usable": "Usable solve", "poor": "Poor solve"}[m["quality"]] +
                             {"tripod": ", tripod shot", "static": ", still camera", "zoom": ", zoom"}.get(meta["kind"], ""))
        set_role(self.verdict, {"good": "good", "usable": "warn", "poor": "bad"}[m["quality"]])
        rows = [("Error", f"{m['rms_px']:.2f} px"),
                ("Frames solved", f"{m['solved_ratio']:.0%}" + (f", {m['interpolated']:,} interpolated" if m["interpolated"] else "")),
                ("Points", f"{m['points']:,}"), ("Parallax", f"{m['parallax_deg']:.1f}°" if meta["kind"] in ("free", "zoom") else "None")]
        html = _table(rows)
        for w in meta["warnings"]:
            html += f"<p style='margin:8px 0 0;color:{theme.T['warn']}'>{w['message']}</p><p style='margin:2px 0 0;color:{theme.T['text2']}'>{w['hint']}</p>"
        self.result.setText(html)

    def _hover(self, t: dict | None) -> None:
        n = len(self.st.selected)
        if t:
            state = ["not reconstructed", "agrees with the camera", "disagrees with the camera", "disabled"][t["state"]]
            ln = int(self.st.tracks.lengths()[t["id"]])
            e = f", {t['error']:.2f} px error" if np.isfinite(t["error"]) else ""
            self.sel.setText(f"Point {t['id']}: {state}{e}, followed for {ln} frames.")
        elif n:
            self.sel.setText(f"{n} selected.")
        else:
            self.sel.setText("Select points in the viewer to check or disable them.")
        self.disable.setEnabled(n > 0)
        self.enable.setEnabled(n > 0)
        self.unreliable.setEnabled(self.st.solve is not None)

    def _disable(self, on: bool) -> None:
        st = self.st
        if not st.selected or st.tracks is None:
            return
        st.checkpoint()
        e = st.project.data["track_edits"]
        cur = set(e["disabled"]) if e.get("key") == st.tracks.folder.name else set()
        e["disabled"] = sorted(cur | st.selected if on else cur - st.selected)
        e["key"] = st.tracks.folder.name
        st.save()
        st.solveChanged.emit()
        st.notice.emit("info", f"{len(e['disabled'])} points are disabled.", "Track and solve again to use the change. The tracks are reused, so only the solve runs.")

    def _select_bad(self) -> None:
        d = self.viewer._proj
        if d:
            self.st.select(d["ids"][d["state"] == 2])

    def _remove_user(self) -> None:
        self.st.checkpoint()
        self.st.project.data["track_edits"]["added"] = []
        self.st.save()
        self.st.solveChanged.emit()

    def _clear_areas(self) -> None:
        self.st.checkpoint()
        self.st.project.data["exclude_regions"] = []
        self.st.save()
        self.st.rangeChanged.emit()

    def _use(self) -> None:
        i = self.solves.currentItem()
        if i:
            self.st.use_solve(i.data(Qt.UserRole))

    def _menu(self, pos) -> None:
        i = self.solves.itemAt(pos)
        if not i:
            return
        sid = i.data(Qt.UserRole)
        m = QMenu(self)
        m.addAction("Use this solve", lambda: self.st.use_solve(sid))

        def rename():
            s = next(s for s in self.st.project.data["solves"] if s["id"] == sid)
            text, ok = QInputDialog.getText(self, "Rename solve", "Name", text=s["label"])
            if ok:
                s["label"] = text.strip()[:60]
                self.st.save()
                self.refresh()
        m.addAction("Rename", rename)
        m.exec(self.solves.mapToGlobal(pos))


# ------------------------------------------------------------------ reconstruction
class ScenePanel(Panel):
    def __init__(self, st: Studio, cloud, win, viewer):
        super().__init__()
        self.st, self.cloud, self.win, self.viewer = st, cloud, win, viewer
        self.section("Build the scene")
        self.build = button("Build scene", self._build, "primary", "box", tip="Reconstruct everything the camera saw as separate, named objects")
        self.detail = combo([("preview", "Fast"), ("balanced", "Balanced"), ("high", "Detailed, takes longer")], lambda v: None, edition.QUALITY)
        self.build_note = label("", "hint", wrap=True)
        self.add(self.build, field("Detail", self.detail), self.build_note)
        self.objects_box = self.section("Objects")
        self.list = QTreeWidget()
        self.list.setHeaderHidden(True)
        self.list.setRootIsDecorated(True)
        self.list.setIndentation(14)
        self.list.setSelectionMode(QTreeWidget.ExtendedSelection)
        self.list.setMinimumHeight(260)
        self.list.itemChanged.connect(self._checked)
        self.list.itemSelectionChanged.connect(self._chosen)
        self.list.itemDoubleClicked.connect(lambda i, _: self._rename() if i.data(0, Qt.UserRole) else None)
        self.fact = label("", "label", wrap=True)
        self.fact.setTextFormat(Qt.RichText)
        self.b_mask = button("Make a mask", self._mask, icon="layers", tip="Outline this object in the footage and add it as a mask layer")
        self.b_name = button("Rename", self._rename)
        self.b_join = button("Join", self._join, tip="Make one object of the selected ones")
        self.add(self.list, self.fact, row(self.b_mask, self.b_name, self.b_join, None, spacing=4))
        self.b_fix = button("Correct an area", lambda: self._draw("fix"), icon="square-dashed", tip="Drag a box in the footage around something that was recognized wrongly")
        self.fix_note = label("Something has the wrong name or color? Press this, drag a box around it in the footage and say what it is, or let the app look again.", "hint", wrap=True)
        self.add(row(self.b_fix, None), self.fix_note)
        self.section("Moving things")
        self.moves = QListWidget()
        self.moves.setMaximumHeight(110)
        self.moves.currentItemChanged.connect(lambda *_: self._move_fact())
        self.moves.itemDoubleClicked.connect(lambda _: self._go_to_move())
        self.move_fact = label("", "label", wrap=True)
        self.move_fact.setTextFormat(Qt.RichText)
        self.b_move = button("Mark a moving thing", lambda: self._draw("moves"), "primary", "move-3d", tip="Drag a box around something that moves. Its way through the scene and its shape are measured")
        self.b_unmove = button("Remove", self._unmove, "quiet")
        self.stands = combo([("auto", "Find out"), ("ground", "It stays on the ground"), ("free", "It flies, falls or is carried")], lambda v: None, "auto")
        self.move_note = label("", "hint", wrap=True)
        self.add(self.moves, self.move_fact, row(self.b_move, self.b_unmove, None), field("Contact", self.stands), self.move_note)
        self.section("Scene")
        self.info = label("", "label", wrap=True)
        self.add(self.info)
        self.section("Ground, origin and size", False)
        self.pick = check("Pick points in the 3D view", self._picking)
        self.count = label("", "hint", wrap=True)
        self.add(self.pick, self.count)
        self.b_ground = button("Set as ground", self._ground, tip="Three or more points on the floor")
        self.b_origin = button("Set as origin", self._origin, tip="One point becomes 0, 0, 0")
        self.add(row(self.b_ground, self.b_origin, None))
        self.dist = number(1.0, 0.0001, 100000, lambda v: None, " m", 3, 0.1)
        self.b_scale = button("Set distance", self._scale, tip="Real distance between two picked points")
        self.add(field("Distance", self.dist), row(self.b_scale, button("Clear picks", self._clear, "quiet"), None))
        self.add(label("Pick two points whose distance you know, such as the width of a door, to give the scene its real size. Drone footage with a flight record gets it automatically.", "hint", wrap=True))
        self.add(row(button("Turn left", lambda: self._turn(5), tip="Turn the scene 5° around the vertical axis"),
                     button("Turn right", lambda: self._turn(-5)), button("Automatic", self._auto, "quiet", tip="Detect the floor and direction again"), None))
        self.section("View", False)
        self.cam = check("Look through the camera", self._through)
        self.color = combo([("objects", "One color per kind"), ("footage", "Footage colors"), ("confidence", "Confidence of points"), ("error", "Error of points")], self._color)
        self.conf = slider(0, 100, 0, self._conf, name="Minimum confidence")
        self.add(self.cam, field("Color", self.color), field("Min. confidence", self.conf))
        cloud.picked.connect(lambda _: self.refresh())
        cloud.objectClicked.connect(self._from_view)
        for s in (st.solveChanged, st.projectChanged):
            s.connect(self.refresh)
        cloud.modelLoaded.connect(self._fill)
        viewer.areaDrawn.connect(self._area)
        st.jobFinished.connect(self._done)
        st.jobChanged.connect(lambda j: self._ready() if j is None or j.get("stage") == "Starting" else None)
        self._fill()

    # --- drawing in the footage ---------------------------------------------
    KINDS = ("building", "tree", "bush", "car", "truck", "person", "road", "floor", "grass", "ground", "water", "wall", "fence", "box", "table", "chair", "sofa", "lamp", "pole", "sign")

    def _draw(self, what: str) -> None:
        """Show the footage and wait for a box."""
        self.cloud.set_show("footage")
        s = self.st.solve
        if s is not None and not s.frames[0] <= self.st.frame <= s.frames[-1]:
            self.st.set_frame(int(s.frames[0]))
        self.st.set_tool(what)

    def _area(self, what: str, box: list) -> None:
        if self.st.busy:
            self.st.notice.emit("warning", "Another job is running.", "Wait for it to finish or cancel it.")
        elif what == "moves":
            if self.st.run("track_move", {"frame": self.viewer.shown, "box": box, "stands": self.stands.currentData(), "engine": self.st.project.data.get("mask_engine", "auto")}):
                return
        else:
            kind = self._ask_kind()
            if kind is not False and self.st.run("correct_scene", {"frame": self.viewer.shown, "box": box, "kind": kind or None}):
                return
        self.viewer.clear_area()

    def _ask_kind(self):
        """What the area shows: a kind, an empty text to look again, or False when nothing was chosen."""
        from studio.scene.build import color_of
        m = QMenu(self)
        again = m.addAction(theme.icon("sparkles", "accent"), "Look again, more closely")
        m.addSeparator()
        for k in self.KINDS:
            pm = QPixmap(14, 14)
            pm.fill(QColor(color_of(k)))
            m.addAction(QIcon(pm), k.capitalize()).setData(k)
        m.addSeparator()
        other = m.addAction("Something else")
        a = m.exec(self.cursor().pos())
        if a is None:
            return False
        if a is again:
            return ""
        if a is other:
            t, ok = QInputDialog.getText(self, "What is it?", "Name", QLineEdit.Normal, "")
            return t.strip().lower()[:40] if ok and t.strip() else False
        return a.data()

    def _done(self, job: str, e: dict) -> None:
        if job not in ("correct_scene", "track_move"):
            return
        self.viewer.clear_area()
        self.st.set_tool("none")
        if e["type"] != "result":
            return
        if job == "correct_scene":
            names = e["result"]["corrected"]["names"]
            self.st.notice.emit("info", "Now there: " + ", ".join(names) + "." if names else "Nothing had to be changed.", "")
        else:
            d = e["result"]["move"]
            self.st.notice.emit("info", f"“{d['name']}” is followed on {d['last'] - d['first'] + 1} frames.", "Export again to use it in Blender.")

    # --- moving things ------------------------------------------------------
    def _fill_moves(self) -> None:
        now = self.moves.currentItem().data(Qt.UserRole) if self.moves.currentItem() else None
        self.moves.clear()
        for b in self.cloud.bodies:
            pm = QPixmap(12, 12)
            pm.fill(QColor(b["color"]))
            i = QListWidgetItem(QIcon(pm), b["name"])
            i.setData(Qt.UserRole, b["id"])
            self.moves.addItem(i)
            if b["id"] == now or self.moves.count() == 1:
                self.moves.setCurrentItem(i)
        some = bool(self.cloud.bodies)
        for w in (self.moves, self.b_unmove, self.move_fact):
            w.setVisible(some)
        self.move_note.setText("Drag a box around a thing that moves by itself, such as a car or a box that is pushed. In Blender your objects can then stand on it, ride on it and be knocked over by it.")
        self._move_fact()

    def _move_now(self) -> dict | None:
        i = self.moves.currentItem()
        return next((b for b in self.cloud.bodies if i and b["id"] == i.data(Qt.UserRole)), None)

    def _move_fact(self) -> None:
        b = self._move_now()
        if b is None:
            self.move_fact.setText("")
            return
        d, u = b["facts"], "m" if self.st.project.data["scene"]["metric"] else "units"
        f = d["facts"]
        e = f["error_px"]
        self.move_fact.setText(_table([("Frames", f"{d['first']} to {d['last']}"), ("Size", " × ".join(f"{v:.2f}" for v in np.ptp(b["scene"][0] @ b["matrix"][0, :3, :3], axis=0)) + f" {u}"),
                                       ("Way", f"{np.linalg.norm(np.diff(b['matrix'][:, :3, 3], axis=0), axis=1).sum():.2f} {u}"),
                                       ("Accuracy", f"{e:.2f} px on {f['points']} points" if e is not None else "Rough, from its outline only")]))

    def _go_to_move(self) -> None:
        b = self._move_now()
        if b:
            self.cloud.set_show("footage")
            self.st.set_frame(int(b["frames"][0]))

    def _unmove(self) -> None:
        from studio.motion.move import remove
        b = self._move_now()
        if b and QMessageBox.question(self, "Remove moving thing", f"Forget how “{b['name']}” moves? Its mask stays in Masking.") == QMessageBox.Yes:
            remove(self.st.project, b["id"])
            self.st.modelChanged.emit()

    # --- the model ---------------------------------------------------------
    def _build(self) -> None:
        self.st.run("build_scene", {"preset": self.detail.currentData()})

    def _ready(self) -> None:
        s = self.st.solve
        free = s is not None and s.meta["kind"] in ("free", "zoom")
        self.build.setEnabled(free and self.st.media_ok() and not self.st.busy)
        self.build_note.setText("The camera did not move through this shot, so distances cannot be measured." if s is not None and not free else
                                "Measures the whole scene and splits it into buildings, trees, cars, furniture and so on. The export takes it to Blender.")
        self.b_move.setEnabled(free and self.st.media_ok() and not self.st.busy)
        self.b_fix.setEnabled(self.cloud.model is not None and self.st.media_ok() and not self.st.busy)
        n = len(self.chosen())
        self.b_mask.setEnabled(n == 1 and not self.st.busy)
        self.b_name.setEnabled(n == 1)
        self.b_join.setEnabled(n > 1)

    def _fill(self) -> None:
        self._filling = True
        self.list.clear()
        m = self.cloud.model
        self.objects_box.setVisible(m is not None)
        if m is not None:
            kinds: dict[str, list] = {}
            for e in m["meta"]["objects"]:
                kinds.setdefault(e["kind"], []).append(e)
            for kind, es in sorted(kinds.items(), key=lambda q: -sum(e["area"] for e in q[1])):
                top = QTreeWidgetItem(self.list) if len(es) > 1 else None
                if top:
                    top.setText(0, f"{kind.capitalize()}, {len(es)} parts" if kind in PARTS else f"{many(kind).capitalize()}, {len(es)}")
                    top.setFlags(top.flags() | Qt.ItemIsUserCheckable | Qt.ItemIsAutoTristate)
                for e in es:
                    i = QTreeWidgetItem(top or self.list)
                    i.setText(0, e["name"])
                    i.setData(0, Qt.UserRole, e["id"])
                    i.setFlags(i.flags() | Qt.ItemIsUserCheckable)
                    i.setCheckState(0, Qt.Unchecked if e["hidden"] else Qt.Checked)
                    pm = QPixmap(12, 12)
                    pm.fill(QColor(e["color"]))
                    i.setIcon(0, QIcon(pm))
        self._filling = False
        self._fill_moves()
        self._chosen()

    _filling = False

    def _items(self) -> list:
        out = []
        for k in range(self.list.topLevelItemCount()):
            t = self.list.topLevelItem(k)
            out += [t.child(j) for j in range(t.childCount())] or [t]
        return out

    def chosen(self) -> list[dict]:
        ids = {i.data(0, Qt.UserRole) for i in self.list.selectedItems()}
        return [e for e in self.cloud.model["meta"]["objects"] if e["id"] in ids] if self.cloud.model else []

    def _chosen(self) -> None:
        if self._filling:
            return
        es = self.chosen()
        self.cloud.set_chosen({e["id"] for e in es})
        u = "m" if self.st.project and self.st.project.data["scene"]["metric"] else "units"
        if len(es) == 1:
            e = es[0]
            rows = [("Size", " × ".join(f"{v:.1f}" for v in e["size"][:2]) + f" {u}, {e['size'][2]:.1f} {u} high"), ("Nearest to the camera", f"{e['distance']:.1f} {u}")]
            self.fact.setText(_table(rows) + ("<p>Not seen by the camera. This surface is filled in.</p>" if e.get("guessed") else ""))
        else:
            self.fact.setText(f"{len(es)} selected" if es else "Click an object here, in the model or on the map.")
        self._ready()

    def _from_view(self, oid: str, add: bool) -> None:
        for i in self._items():
            if i.data(0, Qt.UserRole) == oid:
                if not add:
                    self.list.clearSelection()
                i.setSelected(not (add and i.isSelected()))
                self.list.scrollToItem(i)
                return
        if not add:
            self.list.clearSelection()

    def _checked(self, i, _col) -> None:
        if self._filling:
            return
        oid = i.data(0, Qt.UserRole)
        if oid:
            self.cloud.edit_object(oid, hidden=i.checkState(0) == Qt.Unchecked)

    def _rename(self) -> None:
        es = self.chosen()
        if len(es) == 1:
            t, ok = QInputDialog.getText(self, "Rename object", "Name", QLineEdit.Normal, es[0]["name"])
            if ok and t.strip():
                self.cloud.edit_object(es[0]["id"], name=t.strip()[:60])
                self._fill()

    def _join(self) -> None:
        from studio.scene.build import merge
        ids = [e["id"] for e in self.chosen()]
        if len(ids) > 1:
            merge(self.st.project.path(self.st.project.data["model"]["active"]), ids)
            self.cloud.load_model(True)

    def _mask(self) -> None:
        e = self.chosen()[0]
        self.st.checkpoint()
        x = self.st.project.new_layer(e["name"])
        self.st.layer_id = x.id
        self.st.save()
        self.st.layersChanged.emit()
        self.win.go("masking")
        self.st.run("mask_object", {"object": e["id"], "layer": x.id})

    def _through(self, v):
        self.cloud.through_camera = v
        self.cloud.update()

    def _color(self, v):
        self.cloud.color_by = v
        self.cloud.update()

    def _conf(self, v):
        self.cloud.min_conf = v / 100
        self.cloud.update()

    def _picking(self, v):
        self.cloud.picking = v
        self.refresh()

    def _clear(self):
        self.cloud.picks = []
        self.cloud.update()
        self.refresh()

    def refresh(self) -> None:
        s = self.st.solve
        self.body.setEnabled(s is not None)
        self._ready()
        n = len(self.cloud.picks)
        self.b_ground.setEnabled(n >= 3)
        self.b_origin.setEnabled(n == 1)
        self.b_scale.setEnabled(n == 2)
        if s is None:
            self.info.setText("Track and solve the camera first.")
            return
        d = self.st.project.data["scene"]
        size = np.ptp(np.percentile(self.cloud._xyz, (2, 98), axis=0), axis=0) if len(self.cloud._xyz) else np.zeros(3)
        u = "m" if d["metric"] else "units"
        path = float(np.linalg.norm(np.diff(self.cloud._cams[:, :3, 3], axis=0), axis=1).sum())
        self.info.setText(f"{len(s.xyz):,} points across {size[0]:.2f} × {size[1]:.2f} × {size[2]:.2f} {u}.\nCamera path {path:.2f} {u}.\n"
                          + ("Real-world scale." if d["metric"] else d.get("scale_note") or "Scale is arbitrary.")
                          + ("" if d.get("floor", True) else "\nThe ground is a guess. Pick three points on it and press Set as ground."))
        t = f"{n} picked."
        if n == 2:
            a, b = self.cloud._xyz[self.cloud.picks]
            t = f"2 picked, {np.linalg.norm(a - b):.3f} {u} apart."
        self.count.setText(t if self.cloud.picking or n else "Turn this on, then click points. Click again to remove one.")

    def _apply(self, fn, **kw) -> None:
        try:
            self.st.set_alignment(fn(), **kw)
        except StudioError as e:
            self.st.notice.emit("warning", e.message, e.hint)

    def _ground(self):
        c = self.cloud
        self._apply(lambda: set_ground(self.st.alignment, c._xyz[c.picks], c._cams[len(c._cams) // 2, :3, 3]), floor=True)

    def _origin(self):
        self._apply(lambda: set_origin(self.st.alignment, self.cloud._xyz[self.cloud.picks[0]]))

    def _scale(self):
        a, b = self.cloud._xyz[self.cloud.picks]
        self._apply(lambda: set_distance(self.st.alignment, a, b, self.dist.value()), metric=True, note="Scale set from a known distance.")

    def _turn(self, deg):
        self._apply(lambda: rotate_z(self.st.alignment, deg))

    def _auto(self):
        from studio.reconstruction.alignment import auto_align
        s = self.st.solve
        m, i = auto_align(s.r, s.centers, s.xyz, s.conf, s.meta["kind"])
        self.st.set_alignment(m, metric=False, note=i["note"], floor=i["ground"])


# ------------------------------------------------------------------ masking
class MaskPanel(Panel):
    def __init__(self, st: Studio, viewer, timeline):
        super().__init__()
        self.st, self.viewer, self.timeline = st, viewer, timeline
        self.section("Layers")
        self.list = QListWidget()
        self.list.setFixedHeight(168)
        self.list.currentItemChanged.connect(self._pick)
        self.list.itemDoubleClicked.connect(lambda _: self._rename())
        self.add(self.list, row(tool("plus", "New layer", self._new), tool("pencil", "Rename layer", self._rename), tool("arrow-up", "Move layer up", lambda: self._move(-1)),
                                tool("arrow-down", "Move layer down", lambda: self._move(1)), None, tool("trash-2", "Delete layer", self._delete), spacing=2))
        self.edit = QWidget()
        v = QVBoxLayout(self.edit)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(8)
        self.state = label("", "hint", wrap=True)
        self.accept = button("Use this mask", self._accept, "primary", "check")
        self.discard = button("Discard", self._discard)
        self.confirm = row(self.accept, self.discard, stretch=0)
        self.prop = button("Propagate through the clip", self._propagate, "primary", "layers")
        self.moving = button("This moves", self._moves, icon="move-3d", tip="Measure how this object moves through the scene, for physics and masks in Blender")
        self.keybtn = button("Approve this frame", self._approve, tip="Make the current result a key frame that guides propagation  K")
        self.unkey = button("Remove key frame", self._unkey, "quiet")
        self.every = combo([("", "Every frame"), ("2", "Every second frame, for slower computers")], lambda v: None, "2" if edition.LIGHT else "")
        self.every.setToolTip("Skipped frames are filled in between their neighbours")
        self.all = button("Propagate all layers together", self._propagate_all, tip="Several layers take little longer than one")
        for w in (self.state, self.confirm, self.prop, self.all, field("Speed", self.every), row(self.keybtn, self.unkey, None), row(self.moving, None)):
            v.addWidget(w)
        self.visible = check("Show", lambda x: self._set("visible", x))
        self.occ = check("Covers 3D objects", lambda x: self._set("occluder", x), tip="Exported to Blender as a foreground layer")
        self.excl = check("Ignore when tracking", lambda x: self._set("exclude_from_tracking", x), tip="For moving people, cars and screens")
        v.addWidget(self.visible), v.addWidget(self.occ), v.addWidget(self.excl)
        v.addSpacing(8)
        v.addWidget(label("Edges", "section"))
        self.l_exp, self.l_fea = label("", "hint"), label("", "hint")
        self.expand = slider(-40, 40, 0, lambda x: self._set("expand", x, False), self.st.save, "Expand")
        self.feather = slider(0, 200, 10, lambda x: self._set("feather", x / 10, False), self.st.save, "Feather")
        self.refine = check("Follow image edges", lambda x: self._set("refine_edges", x), tip="Pulls the outline onto real edges, helpful for hair and foliage")
        self.invert = check("Invert", lambda x: self._set("invert", x))
        for w in (field("Expand", self.expand), self.l_exp, field("Feather", self.feather), self.l_fea, self.refine, self.invert):
            v.addWidget(w)
        v.addSpacing(8)
        v.addWidget(label("Depth order", "section"))
        self.order = combo([("auto", "From solved points"), ("front", "Always in front"), ("manual", "Set by hand")],
                           lambda x: (self._set("depth_mode", x), self.refresh()))
        self.dist = number(1, 0.0001, 1e6, self._distance, "", 3, 0.1)
        self.order_note = label("", "hint", wrap=True)
        self.dist_row = field("Distance", self.dist, "Distance from the camera in scene units")
        for w in (field("Order", self.order), self.dist_row, self.order_note):
            v.addWidget(w)
        self.add(self.edit)
        self.section("Model", False)
        self.engine = combo([("auto", "Automatic")] + [(m.id, m.title) for m in MODELS.values() if m.task == "segmentation"] +
                            [("classic", "Without AI")], self._engine)
        self.eng_note = label("", "hint", wrap=True)
        self.suggest = button("Find objects on this frame", lambda: st.run("mask_suggest", {"frame": st.frame, "engine": st.project.data.get("mask_engine", "auto")}), icon="sparkles")
        self.add(field("Model", self.engine), self.eng_note, row(self.suggest, None))
        self.section("Brush", False)
        self.brush = slider(2, 400, 40, lambda x: viewer.set_brush(x), name="Brush size")
        self.add(field("Size", self.brush, "Also with [ and ]"))
        for s in (st.layersChanged, st.projectChanged, st.frameChanged, st.solveChanged):
            s.connect(lambda *_: self.refresh())
        st.masksChanged.connect(lambda *_: self.refresh())
        st.jobChanged.connect(lambda j: self.refresh() if j is None or j.get("stage") == "Starting" else None)

    def _engine(self, v: str) -> None:
        self.st.project.data["mask_engine"] = v
        self.st.save()
        self.refresh()

    def _set(self, k: str, v, save: bool = True) -> None:
        x = self.st.layer
        if x is None or getattr(x, k) == v or self._loading:
            return
        if save:
            self.st.checkpoint()
        setattr(x, k, v)
        self.st.project.put_layer(x)
        if save:
            self.st.save()
        self.st.layersChanged.emit()

    _loading = False

    def _distance(self, v: float) -> None:
        from studio.core.transforms import decompose_similarity
        self._set("manual_distance", v / decompose_similarity(self.st.alignment)[0])

    def refresh(self) -> None:
        st = self.st
        self.body.setEnabled(bool(st.project and st.project.media))
        if not st.project:
            return
        self._loading = True
        try:
            self._fill()
        finally:
            self._loading = False

    def _fill(self) -> None:
        st = self.st
        self.list.blockSignals(True)
        self.list.clear()
        for x in st.project.layers():
            pm = QPixmap(24, 24)
            pm.fill(Qt.transparent)
            from PySide6.QtGui import QPainter
            q = QPainter(pm)
            q.setRenderHint(QPainter.Antialiasing)
            q.setBrush(theme.color(x.color) if x.visible else Qt.NoBrush)
            q.setPen(theme.color(x.color))
            q.drawRoundedRect(4, 4, 16, 16, 4, 4)
            q.end()
            i = QListWidgetItem(QIcon(pm), x.name)
            i.setData(Qt.UserRole, x.id)
            self.list.addItem(i)
            if x.id == st.layer_id:
                self.list.setCurrentItem(i)
        self.list.blockSignals(False)
        x, busy = st.layer, st.busy
        self.edit.setVisible(x is not None)
        eng = st.project.data.get("mask_engine", "auto")
        self.engine.setCurrentIndex(max(0, self.engine.findData(eng)))
        sam = [m for m in MODELS.values() if m.task == "segmentation" and is_installed(m.id)]
        missing = eng in MODELS and not is_installed(eng)
        self.eng_note.setText("This model is not downloaded. Get it in System." if missing else
                              "No AI model is installed, so simple outlines without AI are used. Get a model in System." if not sam and eng == "auto" else "")
        self.eng_note.setVisible(bool(self.eng_note.text()))
        self.suggest.setEnabled(bool(sam) and eng != "classic" and not busy)
        if x is None:
            return
        f = MaskFiles(st.project, x.id)
        frames, keys = self.timeline._mask_frames if self.timeline.lane == "masks" else (np.array(f.frames()), np.array(f.keys()))
        a, b = st.project.frame_range
        prev = st.preview is not None
        self.confirm.setVisible(prev)
        has, is_key = st.frame in frames, st.frame in keys
        n = int(((frames >= a) & (frames <= b)).sum()) if len(frames) else 0
        self.state.setText("Check the outline. Add clicks to improve it, or right-click to remove parts." if prev else
                           "Click the object in the viewer, draw a box around it, or paint it." if not len(keys) else
                           f"{len(keys)} key frame{'s' if len(keys) != 1 else ''}, mask on {n:,} of {b - a + 1:,} frames.")
        self.prop.setVisible(not prev)
        self.prop.setEnabled(bool(len(keys)) and not busy)
        self.all.setVisible(not prev and sum(bool(q.keyframes) for q in st.project.layers()) > 1)
        self.all.setEnabled(not busy)
        self.keybtn.setEnabled(has and not is_key and not prev)
        self.unkey.setEnabled(is_key)
        free = st.solve is not None and st.solve.meta["kind"] in ("free", "zoom")
        self.moving.setEnabled(free and n > 10 and not busy and not prev)
        for w, v in ((self.visible, x.visible), (self.occ, x.occluder), (self.excl, x.exclude_from_tracking), (self.refine, x.refine_edges), (self.invert, x.invert)):
            w.setChecked(v)
        self.expand.setValue(x.expand)
        self.feather.setValue(int(x.feather * 10))
        self.l_exp.setText(f"{x.expand:+d} px" if x.expand else "Unchanged")
        self.l_fea.setText(f"{x.feather:.1f} px")
        self.order.setCurrentIndex(max(0, self.order.findData(x.depth_mode)))
        self.dist_row.setVisible(x.depth_mode == "manual")
        from studio.core.transforms import decompose_similarity
        if x.depth_mode == "manual":
            self.dist.setValue(max(0.0001, x.manual_distance * decompose_similarity(st.alignment)[0]))
        self.order_note.setText({"auto": "3D objects nearer than this layer stay visible, farther ones are covered. Needs a solve with movement and a few points on the object.",
                                 "front": "Covers every 3D object, whatever its distance.",
                                 "manual": "Covers 3D objects beyond this distance. Good for moving objects, which have no solved points."}[x.depth_mode])

    def _pick(self, i, _=None) -> None:
        if i is not None:
            self.st.set_layer(i.data(Qt.UserRole))

    def _new(self) -> None:
        self.st.checkpoint()
        self.st.layer_id = self.st.project.new_layer().id
        self.st.save()
        self.st.layersChanged.emit()

    def _rename(self) -> None:
        x = self.st.layer
        if x:
            t, ok = QInputDialog.getText(self, "Rename layer", "Name", QLineEdit.Normal, x.name)
            if ok and t.strip():
                self._set("name", t.strip()[:60])

    def _move(self, d: int) -> None:
        ls = self.st.project.data["layers"]
        i = next((k for k, x in enumerate(ls) if x["id"] == self.st.layer_id), None)
        if i is not None and 0 <= i + d < len(ls):
            self.st.checkpoint()
            ls[i], ls[i + d] = ls[i + d], ls[i]
            self.st.save()
            self.st.layersChanged.emit()

    def _delete(self) -> None:
        x = self.st.layer
        if x and QMessageBox.question(self, "Delete layer", f"Delete “{x.name}”? You can bring it back with Undo until you close the project.") == QMessageBox.Yes:
            self.st.checkpoint()
            from studio.motion.move import remove
            for d in self.st.moves:  # its movement was measured from this mask
                if d["layer"]["id"] == x.id:
                    remove(self.st.project, d["id"])
                    self.st.modelChanged.emit()
            self.st.project.data["dropped_layers"] = [*self.st.project.data["dropped_layers"], x.id]
            self.st.project.data["layers"] = [q for q in self.st.project.data["layers"] if q["id"] != x.id]
            self.st.layer_id = next((q["id"] for q in self.st.project.data["layers"]), None)
            self.st.save()
            self.st.layersChanged.emit()

    def _accept(self) -> None:
        from studio.media.images import read_gray
        p = self.st.preview
        if p:
            self.st.commit_mask(p["frame"], read_gray(p["path"]), p["engine"])
            self.viewer.prompts = []
            self.viewer.update()

    def _discard(self) -> None:
        self.st.preview = None
        self.viewer.prompts = []
        self.st.masksChanged.emit(self.st.layer_id or "")

    def _approve(self) -> None:
        m = MaskFiles(self.st.project, self.st.layer_id).read(self.st.frame) if self.st.layer else None
        if m is not None:
            self.st.commit_mask(self.st.frame, m)

    def _unkey(self) -> None:
        f = MaskFiles(self.st.project, self.st.layer_id)
        self.st.checkpoint_mask(self.st.layer_id, self.st.frame)
        f.key_path(self.st.frame).unlink(missing_ok=True)
        self.st._refresh_keys(self.st.layer_id)
        self.st.masksChanged.emit(self.st.layer_id)

    def _moves(self) -> None:
        self.st.run("track_move", {"layer": self.st.layer_id})

    def _propagate(self) -> None:
        self._run([self.st.layer_id])

    def _propagate_all(self) -> None:
        self._run([x.id for x in self.st.project.layers() if x.keyframes])

    def _run(self, ids: list[str]) -> None:
        q = {"layers": ids, "engine": self.st.project.data.get("mask_engine", "auto")}
        if self.every.currentData():
            q["step"] = int(self.every.currentData())
        self.st.run("mask_propagate", q)


# ------------------------------------------------------------------ depth
class DepthPanel(Panel):
    def __init__(self, st: Studio, viewer):
        super().__init__()
        self.st, self.viewer = st, viewer
        self.go = button("Estimate depth", lambda: st.run("depth", {"preset": self.preset.currentData()}), "primary", "mountain")
        self.note = label("", "hint", wrap=True)
        self.preset = combo([("preview", "Preview: fastest"), ("balanced", "Balanced"), ("high", "High detail")], lambda v: None, edition.QUALITY)
        self.add(self.go, self.note, field("Quality", self.preset))
        self.section("Result")
        self.state = label("", "label", wrap=True)
        self.align = button("Align to the current solve", lambda: st.run("align_depth"))
        self.add(self.state, row(self.align, None))
        self.section("View")
        self.add(field("Opacity", slider(0, 100, 100, self._opacity, name="Depth opacity")),
                 label("Bright is near, dark is far. Colors are scaled per frame for viewing only.", "hint", wrap=True))
        self.section("What this depth is", False)
        self.add(label("The model judges which surfaces are nearer. It does not measure distance. The studio scales its result with the solved points, "
                       "so it lines up with the 3D scene, and shows the remaining error. Use it for approximate occlusion. For clean edges, use masks.", "label", wrap=True))
        for s in (st.depthChanged, st.projectChanged, st.solveChanged, st.mediaChanged):
            s.connect(self.refresh)
        st.jobChanged.connect(lambda j: self.refresh() if j is None or j.get("stage") == "Starting" else None)

    def _opacity(self, v: int) -> None:
        self.viewer.depth_opacity = v / 100
        self.viewer.update()

    def refresh(self) -> None:
        from studio.storage.files import read_json
        st = self.st
        self.body.setEnabled(bool(st.project and st.project.media))
        if not st.project:
            return
        mid = st.project.data["depth"]["model"]
        ok = is_installed(mid)
        self.go.setEnabled(ok and st.media_ok() and not st.busy)
        self.note.setText("" if ok else f"{MODELS[mid].title} is not downloaded. Get it in System ({MODELS[mid].size / 1e6:.0f} MB).")
        self.note.setVisible(not ok)
        rel = st.project.data["depth"].get("active")
        m = read_json(st.project.path(rel, "depth.json"), None) if rel else None
        self.align.setVisible(False)
        if not m:
            self.state.setText("No depth yet.")
            return
        t = f"Frames {m['first']} to {m['last']} at {m['width']} × {m['height']}.\n"
        if m.get("aligned") and m.get("solve") == st.project.data["active_solve"]:
            t += f"Aligned to the solve. Typical error {100 * m['relative_error']:.1f}% of the distance, measured on {m['aligned_frames']:,} frames."
        elif st.solve is None:
            t += "Relative only. Solve the camera to place it in the scene."
        elif m.get("solve") == st.project.data["active_solve"]:
            t += "It could not be aligned to this solve, which has too few points with depth."
        else:
            t += "Not aligned to the current solve."
            self.align.setVisible(True)
            self.align.setEnabled(not st.busy)
        self.state.setText(t)


# ------------------------------------------------------------------ export
class ExportPage(Panel):
    PARTS = [("camera", "Solved camera"), ("points", "Point cloud"), ("plate", "Footage"), ("masks", "Mask layers"), ("depth", "Depth maps"),
             ("occluders", "Occluder geometry"), ("model", "Reconstructed scene, when it is built")]

    def __init__(self, st: Studio):
        super().__init__(page=True)
        self.st = st
        self.body.setMaximumWidth(760)
        self.setAlignment(Qt.AlignHCenter)
        self.v.setContentsMargins(24, 24, 24, 24)
        self.add(label("Export to Blender", "title"))
        self.issues = QWidget()
        self.iv = QVBoxLayout(self.issues)
        self.iv.setContentsMargins(0, 8, 0, 0)
        self.add(self.issues)
        self.section("Include")
        self.parts = {}
        for k, t in self.PARTS:
            c = check(t, lambda v, k=k: self._part(k, v))
            c.setEnabled(k != "camera")
            self.parts[k] = c
            self.add(c)
        self.section("Footage")
        self.plate = combo([("auto", "Automatic: original file when Blender can use it"), ("h264", "New H.264 file"), ("prores", "New ProRes 422 HQ file, 10 bit"),
                            ("png", "PNG sequence, lossless 8 bit")], lambda v: self._opt("plate", v))
        self.start = number(1, -100000, 1000000, lambda v: self._opt("frame_start", int(v)), "", 0)
        self.add(field("Format", self.plate), field("First frame", self.start, "Frame number of the first exported frame in Blender"))
        self.section("Location")
        self.path = QLineEdit()
        self.path.setReadOnly(True)
        self.add(row(self.path, button("Choose", self._choose), stretch=0))
        self.go = button("Export", self._run, "primary", "package-open")
        self.open = button("Open folder", lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(self.path.text())), icon="folder-open")
        self.v.addSpacing(8)
        self.add(row(self.go, self.open, None))
        self.done = label("", "good", wrap=True)
        self.add(self.done)
        self.section("In Blender")
        self.b_addon = button("Install add-on in Blender", lambda: st.run("install_addon", {}), icon="download")
        self.add(label("1. Install the add-on once with the button below. Or in Blender: Edit, Preferences, Add-ons, Install from Disk, then choose the vfx_tracking_studio zip file.\n"
                       "2. In the 3D view press N, open the VFX Studio tab and choose Import project.\n"
                       "3. Select scene.json in the folder above. Add your 3D objects and render.\n4. For the reconstructed scene, press Import the scene in the same tab.", "label", wrap=True),
                 row(self.b_addon, button("Show the add-on file", self._addon, icon="package-open"), None))
        for s in (st.projectChanged, st.solveChanged, st.layersChanged, st.depthChanged, st.rangeChanged, st.mediaChanged):
            s.connect(self.refresh)
        st.masksChanged.connect(lambda *_: self.refresh())
        st.jobChanged.connect(lambda j: self.refresh() if j is None else self.go.setEnabled(False))
        st.jobFinished.connect(self._finished)

    def showEvent(self, e) -> None:
        super().showEvent(e)
        self.refresh()

    def target(self) -> Path:
        return Path(self.st.project.data["export"].get("target") or self.st.project.path("exports", "blender"))

    def refresh(self) -> None:
        if not self.isVisible():
            return
        st = self.st
        self.body.setEnabled(bool(st.project))
        if not st.project:
            return
        from studio.export.exporter import check as validate
        clear(self.iv)
        found = validate(st.project)
        for c in found:
            ic = {"error": ("circle-alert", "bad"), "warning": ("triangle-alert", "warn"), "info": ("info", "text2")}[c["level"]]
            pic = label()
            pic.setPixmap(theme.pixmap(ic[0], ic[1], 18))
            pic.setAlignment(Qt.AlignTop)
            pic.setFixedWidth(24)
            self.iv.addWidget(row(pic, label(c["text"] + (" " + c["hint"] if c["hint"] else ""), wrap=True), stretch=1))
        if not found:
            self.iv.addWidget(label("Everything is ready.", "good"))
        o = st.project.data["export"]
        for k, c in self.parts.items():
            c.blockSignals(True)
            c.setChecked(k in o["include"])
            c.blockSignals(False)
        self.plate.setCurrentIndex(max(0, self.plate.findData(o["plate"])))
        self.start.blockSignals(True)
        self.start.setValue(o["frame_start"])
        self.start.blockSignals(False)
        self.path.setText(str(self.target()))
        self.go.setEnabled(not st.busy and not any(c["level"] == "error" for c in found))
        self.open.setEnabled(self.target().exists())

    def _part(self, k: str, v: bool) -> None:
        inc = self.st.project.data["export"]["include"]
        self.st.project.data["export"]["include"] = [x for x, _ in self.PARTS if (x in inc and x != k) or (x == k and v)]
        self.st.save()

    def _opt(self, k: str, v) -> None:
        self.st.project.data["export"][k] = v
        self.st.save()

    def _choose(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Export folder", str(self.target().parent))
        if d:
            self._opt("target", d)
            self.refresh()

    def _run(self) -> None:
        self.done.setText("")
        self.st.run("export", {"target": str(self.target())})

    def _finished(self, job: str, e: dict) -> None:
        if job == "export" and e["type"] == "result":
            r = e["result"]["export"]
            parts = [f"{r['frames']:,} frames", f"{r['points']:,} points", f"{r['masks']} mask layer{'s' if r['masks'] != 1 else ''}"]
            parts += ["depth"] if r["depth"] else []
            parts += [f"a scene of {r['model']:,} objects"] if r.get("model") else []
            parts += [f"{r['moves']} moving thing{'s' if r['moves'] != 1 else ''}"] if r.get("moves") else []
            parts += [f"{r['occluders']} occluder{'s' if r['occluders'] != 1 else ''}"] if r["occluders"] else []
            self.done.setText("Exported " + ", ".join(parts) + ".")
        elif job == "install_addon" and e["type"] == "result":
            self.st.notice.emit("info", f"The add-on is installed in Blender {e['result']['addon']['blender']}.", "If Blender is open, restart it. Then press N in the 3D view and open VFX Studio.")

    def _addon(self) -> None:
        from studio.export.blender import addon_zip
        z = addon_zip()
        if z:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(z.parent)))
        else:
            self.st.notice.emit("warning", "The add-on file has not been built.", "Run: uv run python scripts/build_addon.py")


# ------------------------------------------------------------------ diagnostics
class DiagnosticsPage(Panel):
    def __init__(self, st: Studio):
        super().__init__(page=True)
        self.st = st
        self.setAlignment(Qt.AlignHCenter)
        self.body.setMaximumWidth(860)
        self.v.setContentsMargins(24, 24, 24, 24)
        self.add(label("System", "title"))
        self.section("Now")
        self.live = label("", "label", wrap=True)
        self.live.setFont(theme.font(13, tabular=True))
        self.add(self.live)
        self.section("This computer")
        self.hw = label("", "label", wrap=True, select=True)
        self.add(self.hw)
        self.section("AI models")
        self.engine = label("", "label", wrap=True)
        self.b_check = button("Check the graphics card again", self._recheck, "quiet", tip="After a driver update, or when AI jobs are slower than expected")
        self.add(self.engine, row(self.b_check, None), label("Models run on this computer. Nothing you import is uploaded. Downloads come from this project's releases on GitHub and are checked against a fixed checksum.", "hint", wrap=True))
        self.models = QWidget()
        self.mv = QVBoxLayout(self.models)
        self.mv.setContentsMargins(0, 0, 0, 0)
        self.add(self.models)
        self.section("Recent jobs")
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Job", "Result", "Time", "Stages"])
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        self.table.setFixedHeight(200)
        self.table.horizontalHeader().setDefaultAlignment(Qt.AlignLeft)
        self.add(self.table)
        self.section("Benchmark")
        self.bench = label("Measures decoding, tracking, solving, depth and masks on this computer with generated footage. Takes about two minutes.", "hint", wrap=True)
        self.bench.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.b_run = button("Run benchmark", lambda: st.run("benchmark", {"quick": True}), icon="activity")
        self.add(self.bench, row(self.b_run, None))
        self.section("Data")
        from studio.storage.files import app_home
        self.add(label(f"Models, settings and logs are stored in {app_home()}. Everything else stays inside each project folder.", "hint", wrap=True, select=True),
                 row(button("Open data folder", lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(app_home()))), icon="folder-open"), None))
        st.jobFinished.connect(self._job)
        st.jobChanged.connect(lambda j: self._models() if j is None or j.get("stage") == "Starting" else None)

    def showEvent(self, e) -> None:
        super().showEvent(e)
        h = hardware()
        gpu = f"{h['gpu']}, {h['vram_gb']} GB, driver {h['driver']}" if h["gpu"] else NO_NVIDIA
        self.hw.setText(f"{h['cpu']}, {h['cores']} cores\n{h['ram_gb']} GB memory\n{gpu}\n{h['os']}")
        self._models()

    def tick(self) -> None:
        u = usage(self.st.project.root if self.st.project else None)
        t = f"CPU {u['cpu']:.0f}%    Memory {u['ram_used_gb']} of {u['ram_total_gb']} GB    Free disk {u['disk_free_gb']:.0f} GB"
        if u["gpu"] is not None:
            t += f"\nGPU {u['gpu']}%    Video decoder {u['decoder']}%    Video memory {u['vram_used_gb']} of {u['vram_total_gb']} GB"
        self.live.setText(t)

    def _models(self) -> None:
        clear(self.mv)
        d = describe()
        self.engine.setText(f"AI runs on: {d['name']}." + ("" if d["ready"] else " Details are in worker.log.") + "".join(f"\n{k}: {v}" for k, v in d.get("checks", {}).items()))
        for m in MODELS.values():
            have = is_installed(m.id)
            text = label(f"{m.title}\n{m.note} {m.size / 1e6:.0f} MB, {m.license}.", wrap=True)
            act = label("Included" if m.included and have else "Installed", "good") if have else button("Download", lambda i=m.id: self.st.run("download_model", {"model": i}), icon="download")
            if not have:
                act.setEnabled(not self.st.busy)
            page = tool("info", "Open the model page and license", lambda u=m.page: QDesktopServices.openUrl(QUrl(u)))
            self.mv.addWidget(row(text, page, act, stretch=0))
        self.b_run.setEnabled(not self.st.busy)

    def _recheck(self) -> None:
        from studio.storage.files import app_home
        (app_home() / "gpu-check.json").unlink(missing_ok=True)
        self.st.worker.shutdown()
        self._models()
        self.st.notice.emit("info", "The next AI job checks the graphics card again.", "It takes a few seconds longer once.")

    def _job(self, job: str, e: dict) -> None:
        self.table.setRowCount(0)
        for h in self.st.history:
            r = self.table.rowCount()
            self.table.insertRow(r)
            stages = ", ".join(f"{k} {v:.1f} s" for k, v in h["timings"].items()) or " ".join(x for x in (h["message"], h["hint"]) if x)
            for c, v in enumerate((JOB_TITLES[h["job"]], {"result": "Done", "error": "Failed", "cancelled": "Cancelled"}[h["status"]], seconds(h["seconds"]), stages)):
                it = QTableWidgetItem(v)
                it.setToolTip(v)
                if c == 1:
                    it.setForeground(theme.color({"result": "good", "error": "bad", "cancelled": "text2"}[h["status"]]))
                self.table.setItem(r, c, it)
        self.table.resizeColumnsToContents()
        if job == "benchmark" and e["type"] == "result":
            b = e["result"]["benchmark"]
            self.bench.setText("\n".join(f"{x['name']}: {x['value']} {x['unit']}" for x in b["rows"]) + f"\nSaved to {b['file']}")


# ------------------------------------------------------------------ home
class HomePage(Panel):
    opened = Signal(str)

    def __init__(self, st: Studio, win):
        super().__init__(page=True)
        self.st, self.win = st, win
        self.setAlignment(Qt.AlignHCenter)
        self.body.setMaximumWidth(900)
        self.v.setContentsMargins(32, 40, 32, 32)
        self.add(label("Place 3D objects into real footage", "title"),
                 label("Import a clip, solve its camera, mask what stands in front, and continue in Blender.", "label", wrap=True))
        self.v.addSpacing(12)
        self.add(row(button("New project from footage", win.new_project, "primary", "film"), button("Open project", win.open_dialog, icon="folder-open"),
                     button("Watch the tutorial", lambda: win.go("help"), icon="play"), None))
        self.drop = label("You can also drop a video or a numbered image sequence anywhere in this window.", "hint", wrap=True)
        self.add(self.drop)
        self.section("Recent projects")
        self.recent = QListWidget()
        self.recent.setIconSize(QSize(112, 63))
        self.recent.itemActivated.connect(self._open)
        self.recent.itemClicked.connect(self._open)
        self.recent.setContextMenuPolicy(Qt.CustomContextMenu)
        self.recent.customContextMenuRequested.connect(self._menu)
        self.empty = label("Projects you create appear here.", "hint")
        self.add(self.recent, self.empty)
        self.section("Hardware")
        self.hw = label("", "label", wrap=True)
        self.add(self.hw)
        self.v.addStretch(1)
        st.projectChanged.connect(self.refresh)

    def refresh(self) -> None:
        from studio.storage.project import recent_projects
        self.recent.clear()
        items = recent_projects()
        for r in items:
            f = Path(r["path"]) / "media" / "thumb.jpg"
            pm = QPixmap(str(f)) if f.exists() else QPixmap()
            if pm.isNull():
                pm = QPixmap(224, 126)
                pm.fill(theme.color("raised"))
            pm = pm.scaled(224, 126, Qt.KeepAspectRatioByExpanding, Qt.SmoothTransformation).copy(0, 0, 224, 126)
            sub = r["path"] if r["exists"] else "Not found at " + r["path"]
            i = QListWidgetItem(QIcon(pm), f"{r['name']}\n{sub}")
            i.setData(Qt.UserRole, r["path"])
            if not r["exists"]:
                i.setForeground(theme.color("text3"))
            self.recent.addItem(i)
        self.recent.setFixedHeight(min(5, max(1, len(items))) * 77 + 12)
        self.recent.setVisible(bool(items))
        self.empty.setVisible(not items)
        h = hardware()
        self.hw.setText(f"{h['gpu']} with {h['vram_gb']} GB, used for decoding, feature detection and AI" if h["gpu"] else
                        NO_NVIDIA)

    def _open(self, i) -> None:
        self.opened.emit(i.data(Qt.UserRole))

    def _menu(self, pos) -> None:
        i = self.recent.itemAt(pos)
        if i:
            from studio.storage.project import forget_recent
            m = QMenu(self)
            m.addAction("Open folder", lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(i.data(Qt.UserRole))))
            m.addAction("Remove from this list", lambda: (forget_recent(i.data(Qt.UserRole)), self.refresh()))
            m.exec(self.recent.mapToGlobal(pos))


__all__ = ["DepthPanel", "DiagnosticsPage", "ExportPage", "HomePage", "MaskPanel", "MediaPanel", "ScenePanel", "Tools", "TrackingPanel", "UNSOLVED", "ViewTools"]
