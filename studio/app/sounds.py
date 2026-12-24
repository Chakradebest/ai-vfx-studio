"""What the glass sounds like: warm water moving inside a singing bowl. Everything is calculated, there are no recordings.

A translation of Sorty's glass-sounds.ts (MIT, same author). Nothing starts abruptly, nothing is high or hissing, every sound
melts into the same soft room, and all notes come from one open scale, so any order of touches is a melody.
"""

from __future__ import annotations

import functools
import logging
import os
import threading
import time

import numpy as np

RATE = 44100
SCALE = (196, 220, 246.94, 293.66, 329.63, 392, 440, 493.88, 587.33, 659.26)  # G major without its two tense notes
PARTIALS = ((1, 1, 1.5), (1.0035, 0.6, 1.3), (2.002, 0.13, 0.8), (3.01, 0.022, 0.45))
GAP = 0.07  # faster than this it would be a rattle


def _breath(n: int, peak: float, rise: float, fall: float) -> np.ndarray:
    """Swells in like a breath and dies away evenly."""
    t = np.arange(n) / RATE
    up = peak * (1 - np.exp(-t / (rise / 3)))
    return np.where(t < rise, up, peak * (1 - np.exp(-3)) * np.exp(-np.maximum(t - rise, 0) / (fall / 5)))


class _Mix:
    def __init__(self, seconds: float = 3.6):
        self.a = np.zeros((int(seconds * RATE), 2))

    def put(self, wave: np.ndarray, delay: float, side: float) -> None:
        k = int(delay * RATE)
        n = min(len(wave), len(self.a) - k)
        angle = (side + 1) * np.pi / 4
        self.a[k:k + n] += wave[:n, None] * [np.cos(angle), np.sin(angle)] * 1.2

    def drop(self, pitch: float, volume: float, delay: float = 0, side: float = 0) -> None:
        """A round drop of water: a low tone that glides a little upward as it closes."""
        t = np.arange(int(0.4 * RATE)) / RATE
        f = pitch * (1.16 - 0.32 * np.exp(-np.maximum(t - 0.01, 0) / 0.045))
        self.put(np.sin(2 * np.pi * np.cumsum(f) / RATE) * _breath(len(t), volume, 0.022, 0.17), delay, side)

    def bowl(self, pitch: float, volume: float, delay: float = 0, side: float = 0, rise: float = 0.05) -> None:
        """A bowl of glass, touched with something soft."""
        for higher, loud, long in PARTIALS:
            t = np.arange(int((rise + long * 1.6) * RATE)) / RATE
            self.put(np.sin(2 * np.pi * pitch * higher * t) * _breath(len(t), volume * loud, rise, long), delay, side)


@functools.cache
def _room() -> np.ndarray:
    """The echo of a large, dark, quiet space."""
    from scipy.signal import lfilter
    rng, n = np.random.default_rng(7), int(RATE * 1.6)
    noise = lfilter([0.12], [1, -0.88], lfilter([0.12], [1, -0.88], rng.uniform(-1, 1, (n, 2)), axis=0), axis=0)
    age = np.arange(n)[:, None] / n
    echo = noise * np.exp(-6.2 * age) * (1 - age) * np.minimum(1, age / 0.02)
    return echo / np.sqrt((echo**2).sum(0))


@functools.lru_cache(64)
def render(what: str, step: int = 5) -> np.ndarray:
    """One sound as float32 stereo. ``step`` picks the note."""
    from scipy.signal import butter, fftconvolve, sosfilt
    m, note = _Mix(), SCALE[min(max(step, 0), len(SCALE) - 1)]
    if what == "press":
        m.drop(note, 0.17)
    elif what == "pass":
        m.drop(note, 0.085)
    elif what == "select":
        m.drop(note, 0.11)
        m.bowl(note, 0.085, 0.02)
    elif what == "on":
        m.bowl(293.66, 0.085, side=-0.15)
        m.bowl(440, 0.075, 0.1, 0.15, 0.07)
    elif what == "off":
        m.bowl(392, 0.075, side=0.15)
        m.bowl(293.66, 0.08, 0.1, -0.15, 0.07)
    elif what == "open":
        m.bowl(196, 0.05, 0, -0.2, 0.12)
        m.bowl(293.66, 0.045, 0.04, 0, 0.14)
        m.bowl(493.88, 0.022, 0.08, 0.2, 0.16)
    elif what == "flow":
        for i, (k, wait) in enumerate(zip((0.75, 1, 0.84, 1.12, 1.33), (0, 0.065, 0.122, 0.183, 0.24))):
            m.drop(note * k, 0.085 * (1 - i * 0.16), wait, 0.4 - i * 0.2)
        m.bowl(note, 0.075, 0.09, rise=0.09)
    elif what == "done":  # a job has finished
        for i, f in enumerate((293.66, 392, 493.88, 587.33)):
            m.bowl(f, 0.075, i * 0.13, (-0.3, 0.1, -0.1, 0.3)[i], 0.06)
        m.drop(587.33, 0.06, 0.4)
    elif what == "problem":  # low and calm, never an alarm
        m.bowl(246.94, 0.09, 0, -0.1, 0.07)
        m.bowl(196, 0.1, 0.17, 0.1, 0.09)
    else:
        raise ValueError(what)
    soft = sosfilt(butter(2, 1900, fs=RATE, output="sos"), m.a, axis=0)
    wet = np.stack([fftconvolve(soft[:, k], _room()[:, k])[:len(soft)] for k in (0, 1)], 1)
    out = 0.7 * soft + 0.3 * np.roll(wet, int(0.018 * RATE), 0)
    out[-RATE // 5:] *= np.linspace(1, 0, RATE // 5)[:, None]
    end = np.flatnonzero(np.abs(out).max(1) > 2e-4)
    return out[:end[-1] + 1 if len(end) else 1].astype(np.float32)


class _Player:
    """Mixes overlapping sounds into one output stream, which is closed again when nothing plays."""

    def __init__(self):
        self.lock, self.voices, self.stream, self.failed, self.last = threading.Lock(), [], None, False, 0.0

    def play(self, wave: np.ndarray) -> None:
        with self.lock:
            self.voices = self.voices[-11:] + [[wave, 0]]
            if self.stream is not None:
                return
            import sounddevice as sd
            self.stream = sd.OutputStream(samplerate=RATE, channels=2, dtype="float32", latency="low", callback=self._fill,
                                          finished_callback=self._closed)
            self.stream.start()

    def _fill(self, out, frames, _time, _status) -> None:
        import sounddevice as sd
        out[:] = 0
        with self.lock:
            for v in self.voices:
                part = v[0][v[1]:v[1] + frames]
                out[:len(part)] += part
                v[1] += frames
            self.voices = [v for v in self.voices if v[1] < len(v[0])]
            quiet = not self.voices
        np.tanh(out, out=out)  # many at once get softer, never harsh
        if quiet:
            raise sd.CallbackStop

    def _closed(self) -> None:
        with self.lock:
            old, self.stream = self.stream, None
        if old is not None:
            threading.Thread(target=old.close, daemon=True).start()


_player = _Player()
_track: list = []


def play_track(wave: np.ndarray) -> None:
    """Play a longer recording, such as the tutorial's, in place of the previous one."""
    from studio.app import look
    stop_track()
    if not len(wave) or look.prefs.volume == 0 or _silent():
        return
    voice = np.asarray(wave, np.float32) * np.float32(min(1.0, (look.prefs.volume / 100) ** 1.5 * 2.6))
    _track.append(voice)
    try:
        _player.play(voice)
    except Exception as e:  # the picture still plays
        _player.failed = True
        logging.getLogger("studio.app").warning("Sounds are not available: %s", e)


def stop_track() -> None:
    with _player.lock:
        _player.voices = [v for v in _player.voices if not any(v[0] is t for t in _track)]
    _track.clear()


def _silent() -> bool:
    return _player.failed or os.environ.get("QT_QPA_PLATFORM") == "offscreen" or os.environ.get("VFX_STUDIO_MUTE") == "1"


def play(what: str, at: float = 0.5) -> None:
    """Play a sound if they are turned on. ``at`` runs from 0 to 1, such as a place in a list, and sets the pitch."""
    from studio.app import look
    p = look.prefs
    if not (p.results if what in ("done", "problem") else p.sounds) or p.volume == 0 or _silent():
        return
    now = time.monotonic()
    if now - _player.last < GAP:
        return
    _player.last = now
    step = round(min(1.0, max(0.0, at)) * (len(SCALE) - 1))

    def go() -> None:
        try:
            _player.play(render(what, step) * np.float32((p.volume / 100) ** 1.5 * 2.6))
        except Exception as e:  # no sound device, or no PortAudio on this Linux
            _player.failed = True
            logging.getLogger("studio.app").warning("Sounds are not available: %s", e)
    threading.Thread(target=go, daemon=True).start()


def available() -> bool:
    try:
        import sounddevice as sd
        return len(sd.query_devices()) > 0
    except Exception:
        return False
