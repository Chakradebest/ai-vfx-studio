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
os.environ["VFX_STUDIO_MODELS"] = os.environ.get("VFX_STUDIO_MODELS", str(Path.home() / ".ai-vfx-studio/models"))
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
    from PySide6.QtGui import QLinearGradient, QPixmap
    g = QLinearGradient(0, 0, W, H)
    g.setColorAt(0, QColor("#12314A"))
    g.setColorAt(1, QColor("#0B1016"))
    p.fillRect(img.rect(), g)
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

    film.show_pointer = False
    film.chapter("What it does")
    film.say("VFX Studio in two minutes", "Put 3D objects into real video, and let real things stand in front of them.")
    pic = card("How to use VFX Studio", ["From a video to a finished shot in Blender"])
    film.sound("open")
    for _ in range(int(3.2 * FPS)):
        film.frame(pic)
    film.show_pointer = True

    film.chapter("Start a project")
    film.say("1. Start a project", "On Home, press New project from footage. Choose your video, then a folder for the project.")
    hold(1.6)
    b = next(x for x in w.home.findChildren(type(w.panels["tracking"].go)) if "New project" in x.text())
    glide(place(b))
    film.ripple = 0
    film.sound("press")
    hold(0.9)
    w.create(ROOT / "examples/plaza/plaza.mp4", WORK)  # what the two file dialogs would do
    while st.busy or w.viewer.img is None:
        grab()
    film.say("1. Start a project", "Your video opens in Media. The original file is never changed.")
    hold(3.2)

    film.chapter("Track the camera")
    film.say("2. Track the camera", "Open Tracking on the left.")
    click(w.rail["tracking"], sound="flow")
    film.say("2. Track the camera", "Press Track and solve. The app finds points, follows them, and works out how the camera moved.")
    hold(1.2)
    click(w.panels["tracking"].go, after=1.8)
    film.say("2. Track the camera", "Sped up. A 90 second 4K clip takes about a minute on a fast PC.")
    wait(5)
    film.say("2. Track the camera", "\"Good solve\" in green means you can go on. Green points agree with the camera.")
    glide(place(w.panels["tracking"].verdict, 0.35, 0.5))
    hold(3.4)
    film.say("2. Track the camera", "Play the clip with the space bar. The points should stick to the scene.")
    click(w.b_play, after=0)
    for f in range(st.frame, 136, 1):
        st.set_frame(f)
        while w.viewer.shown != f:
            app.processEvents()
        grab()
    w.stop()

    film.chapter("Check the 3D scene")
    film.say("3. Check the 3D scene (optional)", "Scene shows the camera path and the points it found, in 3D.")
    click(w.rail["scene"], sound="flow")
    for i in range(int(6.5 * FPS)):
        w.cloud.yaw = getattr(w.cloud, "yaw", 0) + 0.006 if hasattr(w.cloud, "yaw") else 0
        w.cloud.update()
        if i == int(2.8 * FPS):
            film.say("3. Check the 3D scene (optional)", "For real sizes, pick two points here and enter the distance between them.")
        grab()

    film.chapter("Mask what is in front")
    film.say("4. Mask what stands in front", "Our 3D object will stand behind this brick pillar. So the pillar needs a mask.")
    st.set_frame(72)
    click(w.rail["masking"], sound="flow", after=1.6)
    film.say("4. Mask what stands in front", "Click the pillar. The AI outlines it. Right-click removes a part that does not belong.")
    r = w.viewer._rect()
    click(w.viewer, (r.x() + r.width() * 0.52) / w.viewer.width(), (r.y() + r.height() * 0.45) / w.viewer.height(), sound="select", after=1.2)
    wait(20)
    hold(2.2)
    m = w.panels["masking"]
    film.say("4. Mask what stands in front", "The pillar is selected. Press Use this mask.")
    hold(1.0)
    from PySide6.QtWidgets import QPushButton
    use = next(x for x in m.findChildren(QPushButton) if x.text().strip() == "Use this mask")
    click(use)
    film.say("4. Mask what stands in front", "Then press Propagate through the clip. The mask follows the pillar in every frame. Sped up.")
    click(m.prop, after=0)
    wait(26)
    film.say("4. Mask what stands in front", "Where a mask is wrong, fix that frame with the brush and propagate again.")
    for f in range(6, 138, 1):
        st.set_frame(f)
        while w.viewer.shown != f:
            app.processEvents()
        grab()

    film.chapter("Export")
    film.say("5. Export", "Open Export and press the Export button. It writes one folder with everything Blender needs.")
    click(w.rail["export"], sound="flow", after=2.6)
    click(w.export.go, after=0)
    wait(2)
    hold(2.6)
    film.chapter("Install the Blender add-on")
    film.say("6. Install the Blender add-on, once", "Press Install add-on in Blender. That is all. Close Blender first.")
    reveal(w.export, w.export.b_addon)
    glide(place(w.export.b_addon))
    film.ripple = 0
    film.sound("press")
    hold(3.4)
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
    film.say("7. Import in Blender", "Open Blender. With the mouse over the 3D view, press N. Open the VFX Studio tab on the right.")
    hold(a, 2.2)
    glide(a, where["tab"])
    press()
    b = still("2_panel")
    hold(b, 1.6)
    film.say("7. Import in Blender", "Press Import project and choose scene.json from your export folder.")
    glide(b, where["import"])
    press()
    hold(b, 1.4)
    c = still("3_imported")
    film.say("7. Import in Blender", "Camera, footage, points and mask are there, already lined up.")
    film.sound("done")
    hold(c, 3.4)
    film.chapter("Place your 3D object")
    d = still("4_camera")
    film.say("8. Place your 3D object", "Press Numpad 0 to look through the solved camera. The dots are real points from the video.")
    film.sound("select", 6)
    hold(d, 3.2)
    e = still("5_added")
    film.say("8. Place your 3D object", "Add an object with Shift+A. It appears somewhere in the scene, not yet where it belongs.")
    film.sound("select", 7)
    hold(e, 3.2)
    film.say("8. Place your 3D object", "Press Place on footage, then click the spot where it should stand.")
    glide(e, where["place"])
    press()
    hold(e, 0.7)
    glide(e, where["spot"])
    press()
    f1 = still("6_placed")
    film.say("8. Place your 3D object", "It now stands on the real floor there, at the right distance. That is what keeps it locked.")
    film.sound("done")
    hold(f1, 3.6)
    film.say("8. Place your 3D object", "Add shadow on the ground makes it belong to the scene. Turn your light until the shadows match.")
    glide(f1, where["shadow"])
    press()
    hold(f1, 2.6)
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

    film.say("9. Render", "F12 renders one frame, Ctrl+F12 the whole shot. Neither object moves here. Only the camera does.")
    play(frames)
    film.say("9. Render", "Watch the feet on the floor tiles, and the pillar hiding the orange head at the right moment.")
    play(frames)
    film.say("Now try your own video", "Film while moving sideways, not only turning on the spot. This tutorial stays in Help.")
    pic = card("Your turn", ["Press New project from footage on Home"])
    film.sound("open")
    hold(pic, 3.6)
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
    subprocess.run([tool("ffmpeg"), "-y", "-v", "error", "-f", "concat", "-i", "list.txt", "-i", "sound.wav", "-c:v", "libx264", "-preset", "slow", "-crf", "25",
                    "-g", "60", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "96k", "-movflags", "+faststart", str(out / "tutorial.mp4")], check=True, cwd=WORK)
    chapters = parts[0]["chapters"] + [[round(t + first, 2), n] for t, n in parts[1]["chapters"]]
    (out / "chapters.json").write_text(json.dumps(chapters, indent=1))
    print(f"{total:.0f} seconds, {(out / 'tutorial.mp4').stat().st_size / 1e6:.1f} MB, {len(chapters)} chapters")


if __name__ == "__main__":
    {"app": record_app, "blender": record_blender, "join": join}[sys.argv[1]]()
