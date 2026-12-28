"""Record assets/help/tutorial.mp4 from the real app, Blender and the bundled example.

    uv run python scripts/make_tutorial.py app <work folder>       drives the app and records it
    uv run python scripts/make_tutorial.py blender <work folder>   opens Blender for some seconds and takes pictures of the steps
    blender -b <work folder>/shots/shot.blend --python scripts/tutorial_render.py -- <work folder>/shots/render
    uv run python scripts/make_tutorial.py join <work folder>      puts everything together

Everything shown is what the programs really do. Only waiting is shortened, and the captions say so.
"""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
WORK = Path(sys.argv[2]).resolve()
os.environ["VFX_STUDIO_HOME"] = str(WORK / "home")
os.environ["QT_QPA_PLATFORM"] = "offscreen"
if sys.platform == "win32":
    os.environ["QT_QPA_FONTDIR"] = "C:/Windows/Fonts"

import numpy as np  # noqa: E402
from PySide6.QtCore import QPoint, QPointF, QRectF, Qt  # noqa: E402
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPolygonF  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from studio.app import look, sounds, theme  # noqa: E402
from studio.media.ffmpeg import popen, tool  # noqa: E402

W, H, STRIP, FPS = 1280, 720, 80, 30


class Film:
    """Frames, captions, a pointer and sounds, written straight into a video file."""

    def __init__(self, name: str):
        self.name, self.n = name, 0
        self.p = popen([tool("ffmpeg"), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H + STRIP}", "-r", str(FPS), "-i", "-",
                        "-c:v", "libx264", "-preset", "slow", "-crf", "21", "-pix_fmt", "yuv420p", str(WORK / f"{name}.mp4")], stdin=subprocess.PIPE)
        self.pointer = QPointF(W * 0.6, H * 0.55)
        self.ripple = 99
        self.title = self.text = ""
        self.marks, self.hits = [], []
        self.show_pointer = True

    def chapter(self, name: str) -> None:
        self.marks.append((round(self.n / FPS, 2), name))

    def say(self, title: str, text: str) -> None:
        self.title, self.text = title, text

    def sound(self, what: str, step: int = 5) -> None:
        self.hits.append((round(self.n / FPS, 3), what, step))

    def frame(self, picture: QImage) -> None:
        out = QImage(W, H + STRIP, QImage.Format_RGB888)
        out.fill(QColor("#0B1016"))
        p = QPainter(out)
        p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform | QPainter.TextAntialiasing)
        p.drawImage(QRectF(0, 0, W, H), picture)
        if self.show_pointer:
            if self.ripple < 14:
                k = self.ripple / 14
                p.setPen(QPen(QColor(255, 138, 60, int(230 * (1 - k))), 3))
                p.drawEllipse(self.pointer, 8 + 26 * k, 8 + 26 * k)
            x, y = self.pointer.x(), self.pointer.y()
            p.setPen(QPen(QColor(255, 255, 255), 2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            p.setBrush(QColor("#FF7A1C"))
            p.drawPolygon(QPolygonF([QPointF(x + a, y + b) for a, b in ((0, 0), (22, 9), (12.5, 12.5), (9, 22))]))
        self.ripple += 1
        p.setPen(QColor("#F2F6FA"))
        p.setFont(theme.font(20, 600))
        p.drawText(QRectF(28, H + 10, W - 56, 28), Qt.AlignLeft | Qt.AlignVCenter, self.title)
        p.setPen(QColor("#B4C2CE"))
        p.setFont(theme.font(16))
        p.drawText(QRectF(28, H + 39, W - 56, 28), Qt.AlignLeft | Qt.AlignVCenter, self.text)
        p.end()
        a = np.frombuffer(out.constBits(), np.uint8).reshape(H + STRIP, out.bytesPerLine())[:, :W * 3]
        self.p.stdin.write(a.tobytes())
        self.n += 1

    def close(self) -> None:
        self.p.stdin.close()
        if self.p.wait():
            raise SystemExit("FFmpeg failed")
        (WORK / f"{self.name}.json").write_text(json.dumps({"seconds": self.n / FPS, "chapters": self.marks, "hits": self.hits}))


def ease(k: float) -> float:
    return k * k * (3 - 2 * k)


def card(title: str, lines: list[str]) -> QImage:
    img = QImage(W, H, QImage.Format_RGB888)
    p = QPainter(img)
    p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform | QPainter.TextAntialiasing)
    from PySide6.QtGui import QPixmap
    p.fillRect(img.rect(), QColor("#1B1C1F"))
    p.drawPixmap(QRectF(W / 2 - 90, 120, 180, 180), QPixmap(str(ROOT / "assets/icon.png")), QRectF(0, 0, 512, 512))
    p.setPen(QColor("#F2F6FA"))
    p.setFont(theme.font(40, 600))
    p.drawText(QRectF(0, 330, W, 60), Qt.AlignCenter, title)
    p.setPen(QColor("#B4C2CE"))
    p.setFont(theme.font(22))
    for i, t in enumerate(lines):
        p.drawText(QRectF(0, 410 + i * 38, W, 36), Qt.AlignCenter, t)
    p.end()
    return img


# --- the app ---------------------------------------------------------------
def record_app() -> None:
    from studio.app.main import Window
    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True)
    app = QApplication([])
    theme.apply(app)
    w = Window()
    w.resize(W, H)
    w.show()
    st, film = w.st, Film("app")

    def grab() -> None:
        app.processEvents()
        film.frame(w.grab().toImage())

    def hold(seconds: float) -> None:
        for _ in range(int(seconds * FPS)):
            t = time.perf_counter()
            grab()
            time.sleep(max(0, 1 / FPS - (time.perf_counter() - t)))

    def glide(to: QPointF, seconds: float = 0.8) -> None:
        a = QPointF(film.pointer)
        for i in range(int(seconds * FPS)):
            film.pointer = a + (to - a) * ease((i + 1) / int(seconds * FPS))
            grab()

    def place(widget, x: float = 0.5, y: float = 0.5) -> QPointF:
        return QPointF(widget.mapTo(w, QPoint(int(widget.width() * x), int(widget.height() * y))))

    def click(widget, x: float = 0.5, y: float = 0.5, sound: str = "press", after: float = 0.7) -> None:
        glide(place(widget, x, y))
        film.ripple = 0
        film.sound(sound, 4 + len(film.hits) % 5)
        QTest.mousePress(widget, Qt.LeftButton, pos=QPoint(int(widget.width() * x), int(widget.height() * y)))
        for _ in range(3):
            grab()
        QTest.mouseRelease(widget, Qt.LeftButton, pos=QPoint(int(widget.width() * x), int(widget.height() * y)))
        hold(after)

    def wait(speed: int) -> None:
        """Record a running job, ``speed`` times as fast."""
        while st.busy:
            t = time.perf_counter()
            grab()
            while st.busy and time.perf_counter() - t < speed / FPS:
                app.processEvents()
                time.sleep(0.004)
        film.sound("done")

    def reveal(panel, widget) -> None:
        bar = panel.verticalScrollBar()
        goal = min(bar.maximum(), max(0, widget.mapTo(panel.body, QPoint(0, 0)).y() - panel.viewport().height() + widget.height() + 60))
        a = bar.value()
        for i in range(18):
            bar.setValue(round(a + (goal - a) * ease((i + 1) / 18)))
            grab()

    from PySide6.QtWidgets import QPushButton

    def named(where, text: str):
        return next(x for x in where.findChildren(QPushButton) if x.text().strip() == text and x.isVisibleTo(where))

    def page(key: str, after: float = 0.9) -> None:
        click(w.rail[key], sound="flow", after=after)

    def turn(seconds: float, by: float) -> None:
        """Turn the 3D view slowly by an angle and come to rest."""
        a, n = w.cloud.yaw, int(seconds * FPS)
        for i in range(n):
            w.cloud.yaw = a + by * ease((i + 1) / n)
            w.cloud.update()
            grab()

    def pick(name: str) -> None:
        """Choose an object of the scene in the list, as a click there does."""
        p = w.panels["scene"]
        i = next(q for q in p._items() if q.text(0) == name)
        if i.parent():
            i.parent().setExpanded(True)
        p.list.scrollToItem(i)
        app.processEvents()
        r = p.list.visualItemRect(i)
        glide(QPointF(p.list.viewport().mapTo(w, r.center())))
        film.ripple = 0
        film.sound("select")
        p.list.clearSelection()
        i.setSelected(True)
        hold(0.5)

    def through(a: int, b: int, step: int = 1) -> None:
        for f in range(a, b, step):
            st.set_frame(f)
            while w.viewer.shown != f:
                app.processEvents()
            grab()

    film.show_pointer = False
    film.chapter("What it does")
    film.say("VFX Studio, step by step", "From a video to a finished shot in Blender. Use the chapters below the video to jump.")
    pic = card("How to use VFX Studio", ["Track the camera, rebuild the scene, mask what stands in front,", "and put your own 3D objects into the shot"])
    film.sound("open")
    for _ in range(int(4.5 * FPS)):
        film.frame(pic)
    film.show_pointer = True

    film.chapter("The window")
    film.say("The window", "The pages at the top follow the order of the work: Media, Tracking, Scene, Masking, Depth, Export.")
    for k in ("media", "tracking", "scene", "masking", "depth", "export"):
        glide(place(w.rail[k]), 0.45)
    hold(1.2)
    film.say("The window", "On the right: System shows what your computer does, Help has this video, Preferences has the color themes.")
    for k in ("diagnostics", "help"):
        glide(place(w.rail[k]), 0.5)
        hold(0.6)
    hold(1.2)

    film.chapter("Start a project")
    film.say("1. Start a project", "On Home, press New project from footage. Choose your video, then a folder for the project.")
    hold(1.2)
    glide(place(named(w.home, "New project from footage")))
    film.ripple = 0
    film.sound("press")
    hold(1.2)
    w.create(ROOT / "examples/plaza/plaza.mp4", WORK)  # what the two file dialogs would do
    wait(4)
    while w.viewer.img is None:
        grab()
    film.say("1. Start a project", "Your video opens in Media. The original file is never changed.")
    glide(place(w.panels["media"].facts, 0.5, 0.3))
    hold(3.0)
    film.say("1. Start a project", "The app recognizes the camera by itself. From a drone it also reads the flight record, for real sizes.")
    glide(place(w.panels["media"].facts, 0.4, 0.93))
    hold(4.2)
    film.say("1. Start a project", "Only part of the clip needed? Drag the two handles in the timeline, or press I and O.")
    glide(place(w.timeline, 0.03, 0.6), 1.0)
    hold(2.8)

    film.chapter("Track the camera")
    t = w.panels["tracking"]
    film.say("2. Track the camera", "Open Tracking and press Track and solve. The app works out how the camera moved.")
    page("tracking")
    click(t.go, after=1.2)
    film.say("2. Track the camera", "Sped up. Lens, distortion and rolling shutter are measured on the way. There is nothing to set.")
    wait(5)
    film.say("2. Track the camera", "\"Good solve\" in green means you can go on. Green points agree with the camera.")
    glide(place(t.verdict, 0.35, 0.5))
    hold(3.4)
    film.say("2. Track the camera", "Camera shows what was found: the lens and how sure the app is about it.")
    glide(place(t.cam_facts, 0.5, 0.3))
    hold(3.4)
    film.say("2. Track the camera", "Play the clip with the space bar. The points should stick to the scene.")
    click(w.b_play, after=0)
    through(st.frame, 120)
    w.stop()

    film.chapter("When tracking is not good")
    film.say("When tracking is not good", "Red bars in the timeline are frames to check. First set Quality to High and solve again.")
    glide(place(t.preset))
    hold(3.2)
    film.say("When tracking is not good", "Do cars or people move through the shot? Press R and draw around them, so they are ignored.")
    click(w.stage.track_tools.buttons["region"], after=0.6)
    r = w.viewer._rect()
    at = lambda x, y: ((r.x() + r.width() * x) / w.viewer.width(), (r.y() + r.height() * y) / w.viewer.height())  # noqa: E731
    for x, y in ((0.08, 0.62), (0.26, 0.6), (0.28, 0.84), (0.1, 0.88)):
        click(w.viewer, *at(x, y), sound="select", after=0.12)
    w.viewer._finish_region()
    hold(2.2)
    film.say("When tracking is not good", "Nothing moves in this clip, so we take it back with Ctrl+Z.")
    st.undo()
    film.sound("off")
    hold(1.8)

    film.chapter("Build the 3D scene")
    s = w.panels["scene"]
    st.set_frame(72)
    film.say("3. Build the 3D scene", "Scene shows the camera path and the tracked points in 3D.")
    page("scene")
    turn(2.8, -0.5)
    film.say("3. Build the 3D scene", "Press Build scene. The app measures everything the camera saw and names it. Sped up.")
    click(s.build, after=0)
    wait(22)
    film.say("3. Build the 3D scene", "The whole place as a 3D model, with the picture of your video on it.")
    w.cloud.yaw, w.cloud.pitch = -1.25, 0.5
    w.cloud.dist *= 0.72
    turn(5.5, 0.6)
    film.say("3. Build the 3D scene", "Cars and people that move are left out by themselves. Every object is separate: choose one in the list or in the model.")
    pillar = min((e for e in w.cloud.model["meta"]["objects"] if e["size"][2] > 2 and max(e["size"][:2]) < 2.5), key=lambda e: e["distance"])  # the tall thing nearest to the camera
    assert abs(pillar["center"][0]) < 1 and pillar["center"][1] < 0, pillar
    pick(pillar["name"])
    turn(3.0, -0.45)
    film.say("3. Build the 3D scene", "The names are a first guess. Rename an object with a double-click, or join parts that belong together.")
    glide(place(s.b_name))
    film.ripple = 0
    film.sound("press")
    w.cloud.edit_object(pillar["id"], name="Pillar")
    s._fill()
    pick("Pillar")
    hold(2.4)
    film.chapter("The map")
    film.say("4. The map", "Map shows everything from above: where each object stands, how large it is, and the way of the camera.")
    click(w.stage.view_tools.buttons["map"], after=4.0)
    film.say("4. The map", "Zoom with the mouse wheel, drag to move. Untick objects you do not want in Blender.")
    glide(place(s.list, 0.13, 0.12))
    hold(3.4)
    film.say("4. The map", "Real sizes: under Ground, origin and size, enter one distance you know. Drones with a flight record need nothing.")
    hold(4.2)

    film.chapter("Mask what is in front")
    m = w.panels["masking"]
    film.say("5. Mask what stands in front", "Our 3D object will stand behind this pillar, so the pillar needs a mask. Press Make a mask.")
    pick("Pillar")
    click(s.b_mask, after=0)
    wait(3)
    film.say("5. Mask what stands in front", "The pillar is outlined for you. Without a scene model, click any object in the picture instead.")
    hold(3.8)
    film.say("5. Mask what stands in front", "Something missing? Click it too. Too much? Right-click it. Then press Use this mask.")
    hold(1.8)
    click(named(m, "Use this mask"))
    film.say("5. Mask what stands in front", "Press Propagate through the clip. The mask follows the pillar in every frame.")
    click(m.prop, after=0)
    wait(3)
    film.say("5. Mask what stands in front", "Check it with the arrow keys or the space bar.")
    through(4, 132)
    film.chapter("Correct a mask")
    film.say("6. Correct a mask", "Wrong on a frame? Go there, paint with P or erase with E, and propagate again. Corrections always win.")
    st.set_frame(60)
    while w.viewer.shown != 60:
        app.processEvents()
    click(w.stage.mask_tools.buttons["brush"], after=0.4)
    r = w.viewer._rect()
    glide(QPointF(w.viewer.mapTo(w, QPoint(int(r.x() + r.width() * 0.5), int(r.y() + r.height() * 0.5)))))
    hold(3.2)
    film.say("6. Correct a mask", "Edges: Expand and Feather soften the outline. For several objects, add layers and propagate them together.")
    reveal(m, m.feather)
    glide(place(m.feather))
    hold(3.8)

    film.chapter("Depth, when you need it")
    d = w.panels["depth"]
    film.say("7. Depth (optional)", "Depth tells how far everything is, on every frame. Good for fog, focus and rough cover. Press Estimate depth.")
    page("depth")
    click(d.go, after=0)
    wait(3)
    film.say("7. Depth (optional)", "Bright is near, dark is far. For clean edges use masks, they are more exact.")
    through(10, 110)

    film.chapter("Export")
    film.say("8. Export", "Open Export and press the Export button. It writes one folder with everything Blender needs.")
    page("export", 1.6)
    glide(place(w.export.parts["model"], 0.2, 0.5))
    hold(1.6)
    click(w.export.go, after=0)
    wait(3)
    hold(2.4)
    film.chapter("Install the Blender add-on")
    film.say("9. Install the Blender add-on", "Close Blender and press Install add-on in Blender. Do this once, and again after an update of this app.")
    reveal(w.export, w.export.b_addon)
    glide(place(w.export.b_addon))
    film.ripple = 0
    film.sound("press")
    hold(4.0)
    film.chapter("Themes and settings")
    film.say("Themes and settings", "Preferences has 31 color themes in dark and light, app icons and sounds.")
    from studio.app.appearance import Appearance
    glide(QPointF(W - 60, 18))
    film.ripple = 0
    film.sound("open")
    dialog = Appearance(w)
    for name, mode in (("treehouse", "dark"), ("mixtape", "dark"), ("night-shift", "dark"), ("clear-day", "light"), ("graphite", "dark")):
        look.prefs.theme, look.prefs.mode = name, mode
        theme.apply(app, reload=False)
        film.sound("select")
        hold(1.0)
    dialog.close()
    film.say("Themes and settings", "System shows which AI models you have, and whether they run on your graphics card.")
    page("diagnostics", 3.8)
    film.close()
    (WORK / "target.txt").write_text(str(w.export.target()))
    w.close()
    print("app part:", film.n / FPS, "seconds")


# --- Blender ---------------------------------------------------------------
def record_blender() -> None:
    from studio.export import blender
    exe = blender.find()[0][1]
    env = {**os.environ, "BLENDER_USER_RESOURCES": str(WORK / "blender_user")}  # leaves the real Blender settings alone
    env.pop("QT_QPA_PLATFORM", None)
    (WORK / "shots").mkdir(exist_ok=True)
    subprocess.run([str(exe), "--factory-startup", "--window-geometry", "60", "60", str(W), str(H), "--python", str(ROOT / "scripts/tutorial_blender.py"), "--",
                    str(ROOT / "blender_addon"), (WORK / "target.txt").read_text(), str(WORK / "shots")], check=True, env=env, timeout=300)
    print(sorted(p.name for p in (WORK / "shots").iterdir()))


def join() -> None:
    QApplication([])
    look.prefs = look.Prefs()
    film = Film("blender")
    shots = WORK / "shots"
    where = json.loads((shots / "places.json").read_text())

    def still(name: str) -> QImage:
        q = QImage(str(shots / f"{name}.png"))
        if q.isNull():
            raise SystemExit(f"{name} is missing")
        return q.scaled(W, H, Qt.IgnoreAspectRatio, Qt.SmoothTransformation)

    def hold(img: QImage, seconds: float) -> None:
        for _ in range(int(seconds * FPS)):
            film.frame(img)

    def glide(img: QImage, to: tuple, seconds: float = 0.9) -> None:
        a, b = QPointF(film.pointer), QPointF(*to)
        for i in range(int(seconds * FPS)):
            film.pointer = a + (b - a) * ease((i + 1) / int(seconds * FPS))
            film.frame(img)

    def press() -> None:
        film.ripple = 0
        film.sound("press", 4 + len(film.hits) % 5)

    film.chapter("Import in Blender")
    a = still("1_empty")
    film.say("10. Import in Blender", "Open Blender. With the mouse over the 3D view, press N. Open the VFX Studio tab on the right.")
    hold(a, 2.4)
    glide(a, where["tab"])
    press()
    b = still("2_panel")
    hold(b, 1.8)
    film.say("10. Import in Blender", "Press Import project and choose scene.json from your export folder.")
    glide(b, where["import"])
    press()
    hold(b, 1.6)
    c = still("3_imported")
    film.say("10. Import in Blender", "Camera, footage and mask are there, already lined up. You look through the solved camera.")
    film.sound("done")
    hold(c, 4.2)
    film.chapter("Place your 3D object")
    d = still("4_camera")
    film.say("11. Place your 3D object", "Numpad 0 leaves the solved camera and returns to it. Objects are placed while looking through it.")
    film.sound("select", 6)
    hold(d, 2.8)
    e = still("5_added")
    film.say("11. Place your 3D object", "Add an object with Shift+A. It appears somewhere in the scene, not yet where it belongs.")
    film.sound("select", 7)
    hold(e, 3.2)
    film.say("11. Place your 3D object", "Press Place on footage, then click the spot where it should stand.")
    glide(e, where["place"])
    press()
    hold(e, 0.9)
    glide(e, where["spot"])
    press()
    f1 = still("6_placed")
    film.say("11. Place your 3D object", "It now stands on the real floor there, at the right distance. That is what keeps it locked.")
    film.sound("done")
    hold(f1, 3.8)
    film.say("11. Place your 3D object", "Add shadow on the ground makes it belong to the scene. Turn your light until the shadows match.")
    glide(f1, where["shadow"])
    press()
    hold(f1, 2.8)
    film.chapter("Masks in Blender")
    film.say("Masks in Blender", "On this frame the pillar stands in front, and its mask hides the head. Only the outline of the selection is left.")
    film.sound("select", 6)
    hold(still("6_behind"), 5.0)
    film.say("Masks in Blender", "Show masks in the view, under Occlusion, is switched off here: now the head is drawn over the pillar.")
    film.sound("off")
    hold(still("6_nomask"), 5.0)
    film.say("Masks in Blender", "Switched on again. Turn it off when playback is slow. Renders always use the masks.")
    film.sound("select", 6)
    hold(still("6_behind"), 4.0)
    film.chapter("The scene in Blender")
    film.say("12. The reconstructed scene", "Want the whole place in Blender? Press Import the scene. Every object is its own mesh.")
    glide(f1, where["model"])
    press()
    hold(f1, 0.8)
    g = still("7_model")
    film.sound("done")
    hold(g, 3.6)
    film.say("12. The reconstructed scene", "Now you can film it from anywhere, move things, or change the light.")
    for i in range(1, 4):
        hold(still(f"8_model{i}"), 1.5)
    film.say("12. The reconstructed scene", "In renders it can also stay invisible and only catch shadows, or hide what is behind it.")
    hold(still("8_model3"), 4.0)
    film.chapter("The result")
    film.show_pointer = False
    frames = sorted((shots / "render").glob("*.png"))

    def play(files: list) -> None:
        shown = 0.0
        for k, f in enumerate(files):
            img = QImage(str(f)).scaled(W, H, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            while shown < (k + 1) / 24:  # the clip has 24 pictures a second
                film.frame(img)
                shown += 1 / FPS

    film.say("13. Render", "F12 renders one frame, Ctrl+F12 the whole shot. Neither object moves here. Only the camera does.")
    play(frames)
    film.say("13. Render", "Watch the feet on the floor tiles, and the pillar hiding the orange head at the right moment.")
    play(frames)
    film.chapter("Tips for filming")
    film.say("Tips for filming", "These matter more than any setting.")
    pic = card("Tips for filming", ["Move sideways or around things. Do not only turn on the spot.", "Avoid motion blur: use a short exposure time and enough light.", "Keep the zoom fixed, and still things in the picture."])
    film.sound("open")
    hold(pic, 7.0)
    film.say("Now try your own video", "This tutorial stays in Help, with every step in writing below it.")
    hold(card("Your turn", ["Press New project from footage on Home"]), 3.6)
    film.close()

    parts = [json.loads((WORK / f"{n}.json").read_text()) for n in ("app", "blender")]
    first = parts[0]["seconds"]
    total = first + parts[1]["seconds"]
    track = np.zeros((int((total + 3) * sounds.RATE), 2), np.float32)
    for part, offset in zip(parts, (0, first)):
        for t, what, step in part["hits"]:
            s = sounds.render(what, step) * 1.6
            k = int((t + offset) * sounds.RATE)
            track[k:k + len(s)] += s[:len(track) - k]
    import wave
    with wave.open(str(WORK / "sound.wav"), "wb") as f:
        f.setnchannels(2), f.setsampwidth(2), f.setframerate(sounds.RATE)
        f.writeframes((np.clip(track[:int(total * sounds.RATE)], -1, 1) * 32767).astype("<i2").tobytes())
    (WORK / "list.txt").write_text("file 'app.mp4'\nfile 'blender.mp4'\n")
    out = ROOT / "assets/help"
    out.mkdir(exist_ok=True)
    subprocess.run([tool("ffmpeg"), "-y", "-v", "error", "-f", "concat", "-i", "list.txt", "-i", "sound.wav", "-c:v", "libx264", "-preset", "slow", "-crf", "27",
                    "-g", "60", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "96k", "-movflags", "+faststart", str(out / "tutorial.mp4")], check=True, cwd=WORK)
    chapters = parts[0]["chapters"] + [[round(t + first, 2), n] for t, n in parts[1]["chapters"]]
    (out / "chapters.json").write_text(json.dumps(chapters, indent=1))
    print(f"{total:.0f} seconds, {(out / 'tutorial.mp4').stat().st_size / 1e6:.1f} MB, {len(chapters)} chapters")


if __name__ == "__main__":
    {"app": record_app, "blender": record_blender, "join": join}[sys.argv[1]]()
