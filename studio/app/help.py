"""Help: a tutorial recorded from the real app, the first shot step by step, the Blender add-on, and answers to common problems."""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
from PySide6.QtCore import QRectF, QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QImage, QPainter, QPainterPath
from PySide6.QtWidgets import QGridLayout, QSizePolicy, QWidget

from studio.app import sounds, theme
from studio.app.widgets import Panel, button, label, row, slider, tool

FOLDER = Path(__file__).resolve().parents[2] / "assets" / "help"
GUIDE = "https://github.com/Chakradebest/ai-vfx-studio/blob/main/docs/user_guide/index.md"

STEPS = (
    ("Start a project", "Press New project from footage, choose your video, then a folder for the project. Your video is never changed. The app recognizes the camera by itself.", "home"),
    ("Track the camera", "Press Track and solve. \"Good solve\" in green means you can go on. There is nothing to set: lens, distortion and rolling shutter are measured.", "tracking"),
    ("Mark what moves (optional)", "In Scene, press Mark a moving thing and drag a box around a car, a box or anything stiff that moves. Its way through the scene and its shape are measured in about a minute.", "scene"),
    ("Build the 3D scene (optional)", "Press Build scene. You get a 3D model of the place in which every object is separate and has a name, and a map that shows where everything is.", "scene"),
    ("Mask what stands in front (optional)", "Choose the object in Scene and press Make a mask, or click it in Masking. Press Use this mask, then Propagate through the clip.", "masking"),
    ("Estimate depth (optional)", "Only for fog, focus effects or rough cover against many surfaces. For clean edges, masks are better.", "depth"),
    ("Export", "Press Export. Blender opens the file scene.json in that folder.", "export"),
)
BLENDER = ("1. Press the button below once. After an update of this app the add-on in Blender is updated by itself; restart Blender if it was open.\n"
           "2. Open Blender, move the mouse over the 3D view and press N. Open the VFX Studio tab.\n"
           "3. Press Import project and choose scene.json from your export folder. Or do everything in Blender: drag a video into the 3D view, or press Track a video.\n"
           "4. Fast shows footage, masks and your objects together. Rendered adds real light and shadows. 3D scene lets you walk around.\n"
           "5. Under Add objects choose a shape, text or your own model, press Add with a click, and click where it goes. On the ground it stands, on a wall it hangs.\n"
           "6. Press Match light and shadows.\n"
           "7. Press Render video. You get an mp4 with the original sound next to your footage. Nothing is ever overwritten.")
SHOTS = ("A video with cuts has several shots, and each needs a camera of its own. In Media press Track every shot, then double-click a shot to open it.\n"
         "In Blender every shot gets a scene of its own, so what you add to one stays out of the others. The scene Whole video plays and renders them all.")
DOTS = ("In Scene, Footage shows every dot in the color of what it lies on: orange for floors, roads and ground, blue for buildings and walls, green for trees, red for cars, and a color of its own for everything else.\n"
        "Is something wrong? Press Correct an area, drag a box around it and say what it is, or choose Look again, more closely. The correction holds for the whole scene and is kept when you build it again.")
MOVING = ("In the app: Scene, Mark a moving thing, then drag a box around it. Or in Masking: choose its mask and press This moves.\n"
          "In Blender: press Mark a moving thing and drag a box. The app does the work in the background, and the result appears by itself.\n"
          "What you put on it rides along, and what stands in its way is pushed over.\n"
          "It is for stiff things such as cars and boxes. For people use Cut out.\n"
          "Very small or smooth things are followed by their outline only, which is less exact. The app says so.")
PHYSICS = ("Select an object of your own. Under Physics choose what it is: Solid, Jelly, Fixed or No physics. Then press Calculate physics and play.\n"
           "Your objects fall, stand on real surfaces, bounce off walls and ride on moving things. Weight, Bounce and, for jelly, Softness change how they behave.\n"
           "Stay until hit keeps an object in place until something runs into it. Press Calculate physics again after every change.\n"
           "Remove physics puts everything back to where you placed it.")
CUT = ("Press Cut out and click on a person or a thing. It is outlined in every frame, and your objects go behind it.\n"
       "Shift and click adds something to the chosen cut-out, Alt and click takes something away.\n"
       "People who were cut out also push over what stands in their way. Others bump into it, under the list, switches that off.")
BREAK = ("Go to the frame where it should happen. Under Physics, Break the ground, choose a steel ball, your selected object, or It falls in. Press the button and click the ground.\n"
         "The pieces carry the real picture of the ground. The small x removes the break again.")
PAINT = ("Select a building of the reconstructed scene, or a shape you lined up with it. Under Reconstructed scene choose a picture and press Paint it.\n"
         "The picture goes round the building and keeps the light and the structure of the wall. A little later its edges become exact, because the app cuts the building out.")
LIGHT = ("Match light and shadows puts the sun where it stands in the footage and lights your objects with the colors of the place. Your shadows fall on the real ground and walls, and mirrors show the real surroundings.\n"
         "The sun is found from the shadows in the picture. Drone clips with a flight record use the exact time and place instead. Nothing of that leaves your computer.\n"
         "It needs the reconstructed scene. Without it the light is soft and a guess.\n"
         "Not quite right? Press Turn the sun and move the end of the shadow with the mouse. Sunny and Cloudy change the weather. Save HDRI writes the light for other scenes.")
MASKS = ("Blender's normal gray view never shows masks. Press Fast or Rendered at the top of the tab.\n"
         "By distance hides only what is behind the masked object, measured at every pixel. Build the scene before you export for the most exact result.\n"
         "Blender says that an export was made by an older studio? Press Export again there. Older exports have less exact masks.\n"
         "The hidden Occluder object has the shape of the masked thing. You only need it for masks without compositing.")
SCENE = ("Import the scene brings in the 3D model: one mesh for every building, tree, piece of furniture and so on, with the picture of your video on it. Build the place in 3D makes it, when the app has not done so yet.\n"
         "Picture, By kind and Lines change how it looks while you work: with the footage on it, blue walls and orange ground, or a net.\n"
         "In renders: Catches shadows is the usual choice. The footage shows the place, and the model hides, shades and reflects. Visible renders the model itself, for new camera moves.\n"
         "Set floor and Set size, under Floor and size, correct the ground and the real size. Nothing moves in the picture.")
SCENE_TIPS = ("Move around the place while filming. What the camera never saw cannot be built; such ground is filled in and named Filled ground.\n"
              "Names are a first guess of the AI. Rename an object with a double-click. Join parts that belong together: hold Ctrl, choose them, press Join.\n"
              "Without a graphics card, choose Detailed for better names. It takes longer.\n"
              "Cars and people that move are recognized and left out, also from the picture on the model. Parked cars stay.\n"
              "A scene from an older version has wrong names or cars on the road? Press Build scene again.\n"
              "Real sizes: under Ground, origin and size, pick two points and enter their distance. Drone clips with a flight record get their real size by themselves.")
PROBLEMS = (
    ("Poor solve", "Set Quality to High and solve again. In Tracking, press R and draw around moving cars or people so they are ignored."),
    ("Insufficient parallax", "The camera only turned in place. Film again while moving sideways or around things."),
    ("The object slides in Blender", "It is probably at the wrong distance. Select it, press Move the selected object and click the surface it should stand on. "
     "If it still slides, look for red bars in the Tracking timeline: those frames are uncertain."),
    ("No floor was found", "The ground in Blender is then a guess. In Scene, open Ground, origin and size, pick three points on the ground and press Set as ground, or press Set floor in Blender."),
    ("The mask loses the object", "Go to that frame, correct it with the brush or a click, and propagate again. Your corrections always win."),
    ("Masks look wrong in Blender", "Press Fast or Rendered at the top of the VFX Studio tab. Does the tab say that the export is older? Press Export again. Projects from before version 0.3 need this once."),
    ("Blender cannot find the studio", "Open VFX Studio once after installing it. It then tells the add-on where it is."),
    ("This project is open in VFX Studio", "Building the scene and setting floor or size from Blender change the project. Close it in the app first, or do it there."),
    ("The moving thing drifts", "Draw the box on a frame where it is large and completely visible. Is it carried or thrown? Choose It flies, falls or is carried."),
    ("Objects jump when physics starts", "They overlap with something. Move them a little apart, then press Calculate physics again."),
    ("A mask covers the wrong thing", "In Masking, change Order under Depth order. In Blender, change the layer's distance under Cut out and masks."),
    ("Masks or depth are slow", "Open System. It says whether AI runs on your graphics card. After a driver update, press Check the graphics card again. "
     "On a small laptop choose the Preview quality, and Every second frame for masks."),
    ("The scene has holes or bent surfaces", "Those places were seen from too few sides. Choose Detailed, or film more slowly around them."),
    ("There is no VFX Studio tab in Blender", "Restart Blender after installing the add-on, then press N with the mouse over the 3D view."),
)


class Player(QWidget):
    """Plays one video. Frames are decoded on a thread and never more than a few at a time."""

    moved = Signal(float)
    stateChanged = Signal(bool)

    def __init__(self, path: Path):
        super().__init__()
        self.path = path
        self.duration, self.size_ = 0.0, (1280, 800)
        self.image: QImage | None = None
        self.error = ""
        self.at = 0.0
        self.playing = False
        self._queue: deque = deque()
        self._lock = threading.Condition()
        self._epoch = 0
        self._stop = False
        self._thread: threading.Thread | None = None
        self._begun = 0.0
        self._sound: np.ndarray | None = None
        self.timer = QTimer(self, interval=10, timeout=self._tick)
        self.timer.setTimerType(Qt.PreciseTimer)
        self.setCursor(Qt.PointingHandCursor)
        self.setAccessibleName("Tutorial video")
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        try:
            import av
            with av.open(str(path)) as c:
                v = c.streams.video[0]
                self.duration, self.size_ = c.duration / av.time_base, (v.codec_context.width, v.codec_context.height)
        except Exception as e:  # shown in the picture's place
            self.error = f"The tutorial video could not be opened: {e}"

    def resizeEvent(self, _) -> None:
        self.setFixedHeight(round(self.width() * self.size_[1] / self.size_[0]))

    def showEvent(self, e) -> None:
        super().showEvent(e)
        if self.image is None and not self.error:
            self.seek(self.at)

    def hideEvent(self, e) -> None:
        super().hideEvent(e)
        self.pause()

    # --- decoding ----------------------------------------------------------
    def _decode(self, start: float, epoch: int) -> None:
        import av
        try:
            with av.open(str(self.path)) as c:
                v = c.streams.video[0]
                v.codec_context.thread_type = "AUTO"
                c.seek(int(start * av.time_base), backward=True)
                for f in c.decode(v):
                    if f.time is None or f.time < start - 0.02:
                        continue
                    a = f.to_ndarray(format="rgb24")
                    q = QImage(a.data, a.shape[1], a.shape[0], a.strides[0], QImage.Format_RGB888).copy()
                    with self._lock:
                        while len(self._queue) >= 6 and epoch == self._epoch and not self._stop:
                            self._lock.wait(0.2)
                        if epoch != self._epoch or self._stop:
                            return
                        self._queue.append((f.time, q))
        except Exception as e:
            self.error = f"The tutorial video could not be read: {e}"

    def _audio(self) -> np.ndarray:
        if self._sound is None:
            import av
            parts = []
            with av.open(str(self.path)) as c:
                if c.streams.audio:
                    r = av.AudioResampler(format="flt", layout="stereo", rate=sounds.RATE)
                    for f in c.decode(c.streams.audio[0]):
                        parts += [x.to_ndarray().reshape(-1, 2) for x in r.resample(f)]
            self._sound = np.concatenate(parts) if parts else np.zeros((0, 2), np.float32)
        return self._sound

    def seek(self, t: float) -> None:
        t = min(max(0.0, t), max(0.0, self.duration - 0.1))
        with self._lock:
            self._epoch += 1
            self._queue.clear()
            self._lock.notify_all()
            epoch = self._epoch
        self.at = t
        self._thread = threading.Thread(target=self._decode, args=(t, epoch), daemon=True)
        self._thread.start()
        self._begun = time.perf_counter() - t
        if self.playing:
            sounds.play_track(self._audio()[int(t * sounds.RATE):])
        self._first = True
        self.timer.start()
        self.moved.emit(t)

    def play(self) -> None:
        if self.error or self.playing:
            return
        self.playing = True
        self.stateChanged.emit(True)
        self.seek(0.0 if self.at >= self.duration - 0.2 else self.at)

    def pause(self) -> None:
        if self.playing:
            self.playing = False
            sounds.stop_track()
            self.timer.stop()
            self.stateChanged.emit(False)

    def toggle(self) -> None:
        (self.pause if self.playing else self.play)()

    def _tick(self) -> None:
        now = time.perf_counter() - self._begun
        shown = None
        with self._lock:
            while self._queue and (self._first or self._queue[0][0] <= now):
                shown = self._queue.popleft()
                self._first = False
                if not self.playing:
                    break
            self._lock.notify_all()
        if shown:
            self.at, self.image = shown
            self.update()
            self.moved.emit(self.at)
            if not self.playing:
                self.timer.stop()
        if self.playing and now >= self.duration:
            self.pause()

    def shutdown(self) -> None:
        self.pause()
        with self._lock:
            self._stop = True
            self._lock.notify_all()

    # --- picture -----------------------------------------------------------
    def paintEvent(self, _) -> None:
        p = QPainter(self)
        p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        r = QRectF(self.rect())
        clip = QPainterPath()
        clip.addRect(r)
        p.setClipPath(clip)
        p.fillRect(r, theme.stage("well"))
        if self.error:
            p.setPen(theme.stage("bad"))
            p.drawText(r.adjusted(30, 0, -30, 0), Qt.AlignCenter | Qt.TextWordWrap, self.error)
            return
        if self.image:
            p.drawImage(r, self.image)
        if not self.playing:
            c = r.center()
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(10, 14, 22, 170))
            p.drawEllipse(c, 38, 38)
            pm = theme.pixmap("play", "#FFFFFF", 34)
            p.drawPixmap(int(c.x() - 15), int(c.y() - 17), pm)

    def mousePressEvent(self, e) -> None:
        if e.button() == Qt.LeftButton:
            self.setFocus()
            self.toggle()


def clock(t: float) -> str:
    return f"{int(t) // 60}:{int(t) % 60:02d}"


class HelpPage(Panel):
    def __init__(self, st, win):
        super().__init__(page=True)
        self.st, self.win = st, win
        self.setAlignment(Qt.AlignHCenter)
        self.body.setMaximumWidth(900)
        self.v.setContentsMargins(24, 24, 24, 32)
        self.add(label("Help", "title"), label("Watch the tutorial, jump to a chapter, or follow the steps in writing below.", "label"))
        self.player = Player(FOLDER / "tutorial.mp4")
        self.add(self.player)
        self.b_play = tool("play", "Play or pause", self.player.toggle)
        self.bar = slider(0, 1000, 0, lambda v: None, name="Position in the tutorial")
        self.bar.sliderMoved.connect(lambda v: self.player.seek(v / 1000 * self.player.duration))
        self.bar.actionTriggered.connect(lambda _: QTimer.singleShot(0, self._jumped))
        self.time = label("", "hint")
        self.time.setFont(theme.font(12, tabular=True))
        self.add(row(self.b_play, self.bar, self.time, stretch=1))
        self.player.moved.connect(self._moved)
        self.player.stateChanged.connect(lambda on: theme.set_icon(self.b_play, "pause" if on else "play"))
        self._moved(0.0)
        try:
            chapters = json.loads((FOLDER / "chapters.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            chapters = []
        w = QWidget()
        g = QGridLayout(w)
        g.setContentsMargins(0, 0, 0, 0)
        g.setSpacing(6)
        for i, (t, name) in enumerate(chapters):
            g.addWidget(button(f"{clock(t)}  {name}", lambda t=t: self._chapter(t), "chip"), i // 4, i % 4)
        self.add(w)

        self.section("Your first shot")
        self.need: list = []  # buttons that lead to parts which need a project
        for i, (name, text, space) in enumerate(STEPS):
            t = label(f"{i + 1}. {name}\n{text}", wrap=True)
            b = button("Open", lambda s=space: win.go(s), tip="Opens this part of the app")
            b.setAccessibleName(f"Open {name}")
            if space != "home":
                self.need.append(b)
            self.add(row(t, b, stretch=0))
        self.section("Blender")
        self.b_addon = button("Install add-on in Blender", lambda: st.run("install_addon", {}), icon="download")
        self.add(label("The add-on comes with this app. Installing it takes one click.", "label", wrap=True), label(BLENDER, "label", wrap=True),
                 row(self.b_addon, button("Show the add-on file", lambda: win.export._addon(), icon="package-open"), None),
                 label("The button uses your newest Blender, 4.2 or later. For another one, choose Edit, Preferences, Add-ons, Install from Disk in Blender, "
                       "and pick the file that Show the add-on file opens.", "hint", wrap=True))
        for name, text in (("Colors of the dots, and correcting mistakes", DOTS), ("Moving things", MOVING), ("Videos with several shots", SHOTS), ("Physics in Blender", PHYSICS), ("People in front", CUT), ("Breaking the ground", BREAK),
                           ("Light and shadows", LIGHT), ("Painting a building", PAINT), ("Masks in Blender", MASKS), ("The reconstructed scene in Blender", SCENE)):
            self.section(name)
            self.add(label(text, "label", wrap=True))
        self.section("Good to know about scenes")
        self.add(label(SCENE_TIPS, "label", wrap=True))
        self.section("When something goes wrong")
        for name, text in PROBLEMS:
            self.add(label(f"{name}\n{text}", wrap=True))
        self.section("More")
        self.add(row(button("Keyboard shortcuts", win._shortcuts, tip="F1"), button("Full guide", lambda: QDesktopServices.openUrl(QUrl(GUIDE)), icon="link"),
                     button("About and licenses", win._about), None))
        self.b_play.setIconSize(QSize(20, 20))
        st.jobChanged.connect(lambda j: self.b_addon.setEnabled(j is None))
        st.projectChanged.connect(self._project)
        self._project()

    def _project(self) -> None:
        for b in self.need:
            b.setEnabled(self.st.project is not None)

    def _chapter(self, t: float) -> None:
        self.verticalScrollBar().setValue(0)
        self.player.seek(t)
        self.player.play()

    def _jumped(self) -> None:
        if not self.bar.isSliderDown():
            self.player.seek(self.bar.value() / 1000 * self.player.duration)

    def _moved(self, t: float) -> None:
        if not self.bar.isSliderDown():
            self.bar.setValue(round(1000 * t / max(0.1, self.player.duration)))
        self.time.setText(f"{clock(t)} of {clock(self.player.duration)}")
