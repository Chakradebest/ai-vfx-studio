"""Preferences and color themes.

The color math, the Sorty themes and the way roles are derived from them come from Sorty; the Sky themes from AeroFlow
(both MIT, same author, see THIRD_PARTY_NOTICES.md). A theme sets the grays, the accent and the window's color. Good, warning
and bad keep their meaning, and nearly their color, in every theme.
"""

from __future__ import annotations

import functools
import json
import math
from dataclasses import asdict, dataclass, field, fields

Rgb = tuple[int, int, int]


# --- color -----------------------------------------------------------------
@functools.lru_cache(4096)
def oklch(lightness: float, chroma: float, hue: float) -> Rgb:
    """OKLCH to sRGB. Color that a screen cannot show is reduced instead of shifting its hue."""
    h = math.radians(hue)
    while True:
        a, b = chroma * math.cos(h), chroma * math.sin(h)
        l1 = (lightness + 0.3963377774 * a + 0.2158037573 * b) ** 3
        m1 = (lightness - 0.1055613458 * a - 0.0638541728 * b) ** 3
        s1 = (lightness - 0.0894841775 * a - 1.291485548 * b) ** 3
        rgb = (4.0767416621 * l1 - 3.3077115913 * m1 + 0.2309699292 * s1, -1.2684380046 * l1 + 2.6097574011 * m1 - 0.3413193965 * s1,
               -0.0041960863 * l1 - 0.7034186147 * m1 + 1.707614701 * s1)
        if chroma <= 0 or all(-0.0005 <= c <= 1.0005 for c in rgb):
            return tuple(round(255 * (12.92 * v if v <= 0.0031308 else 1.055 * v ** (1 / 2.4) - 0.055))
                         for v in (min(1.0, max(0.0, c)) for c in rgb))
        chroma = max(0.0, chroma - 0.004)


def luminance(c: Rgb) -> float:
    v = [x / 255 for x in c]
    v = [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in v]
    return 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2]


def contrast(a: Rgb, b: Rgb) -> float:
    x, y = luminance(a), luminance(b)
    return (max(x, y) + 0.05) / (min(x, y) + 0.05)


def mix(top: Rgb, bottom: Rgb, opacity: float) -> Rgb:
    return tuple(round(t * opacity + b * (1 - opacity)) for t, b in zip(top, bottom))


def readable(c: Rgb, ground: Rgb, ratio: float) -> Rgb:
    """The color itself, or the nearest one toward black or white that can be read on the ground."""
    end = (255, 255, 255) if luminance(ground) < 0.18 else (0, 0, 0)
    for k in range(21):
        m = mix(end, c, k / 20)
        if contrast(m, ground) >= ratio:
            return m
    return end


def hexed(c: Rgb) -> str:
    return "#%02X%02X%02X" % c


def parse(h: str) -> Rgb:
    h = h.lstrip("#")
    return int(h[:2], 16), int(h[2:4], 16), int(h[4:6], 16)


# --- themes ----------------------------------------------------------------
@dataclass(frozen=True)
class Theme:
    id: str
    name: str
    group: str
    gray: tuple[float, float]  # hue, chroma
    accent: tuple[float, float]
    accent_light: tuple[float, float] | None = None  # lightness in light and dark
    frame: tuple | None = None  # window color, light and dark
    ink: bool = False  # main buttons in text color, which leaves the accent for what is selected
    deeper: float = 0.0
    always: str = ""  # has only a dark or a light version
    corners: float = 1.0
    strong: bool = False  # stronger contrast
    titles: str = ""
    fixed: dict | None = field(default=None, hash=False, compare=False)  # colors given outright


def sky(id: str, name: str, light: bool, canvas: str, tint: str, text: str, quiet: str, accent: str) -> Theme:
    return Theme(id, name, "Sky", (0, 0), (0, 0), always="light" if light else "dark", ink=True, corners=1.15,
                 fixed={"canvas": canvas, "tint": tint, "text": text, "text2": quiet, "accent": accent})


THEMES: tuple[Theme, ...] = (
    Theme("fjord", "Fjord", "Everyday", (235, 0.014), (232, 0.105)),
    Theme("graphite", "Graphite", "Everyday", (265, 0.006), (262, 0.17), ink=True),
    Theme("clear-day", "Clear Day", "Everyday", (240, 0.004), (250, 0.15)),
    Theme("dots", "Dot Matrix", "Everyday", (0, 0), (27, 0.2), frame=((0.93, 0, 0), (0.145, 0, 0)), ink=True, deeper=0.06, titles="Bahnschrift"),
    Theme("blackout", "Blackout", "Everyday", (260, 0.004), (235, 0.1), deeper=0.215, always="dark"),
    Theme("duck-pond", "Duck Pond", "Bright", (235, 0.014), (240, 0.14), frame=((0.935, 0.095, 98), (0.24, 0.04, 235)), corners=1.6),
    Theme("treehouse", "Treehouse", "Bright", (145, 0.014), (148, 0.13), frame=((0.915, 0.07, 138), (0.23, 0.035, 150)), corners=1.6),
    Theme("space-camp", "Space Camp", "Bright", (268, 0.02), (42, 0.15), frame=((0.9, 0.05, 292), (0.2, 0.065, 275)), corners=1.6),
    Theme("gummy-bear", "Gummy Bear", "Bright", (15, 0.012), (18, 0.19), frame=((0.91, 0.055, 20), (0.23, 0.045, 12)), corners=1.6),
    Theme("mixtape", "Mixtape", "Vivid", (300, 0.014), (305, 0.17), frame=((0.905, 0.12, 85), (0.23, 0.05, 305)), corners=1.3),
    Theme("sticker", "Sticker Sheet", "Vivid", (350, 0.01), (355, 0.2), frame=((0.93, 0.13, 118), (0.22, 0.045, 352)), corners=1.3),
    Theme("chrome", "Liquid Chrome", "Vivid", (265, 0.01), (265, 0.03), accent_light=(0.34, 0.9), frame=((0.895, 0.012, 265), (0.14, 0.008, 265)), deeper=0.055, corners=1.3),
    Theme("arcade", "Arcade", "Vivid", (285, 0.022), (178, 0.14), accent_light=(0.47, 0.86), frame=((0.905, 0.05, 178), (0.17, 0.06, 285)), deeper=0.04, corners=1.3),
    Theme("vinyl", "Vinyl", "Warm", (205, 0.012), (33, 0.17), frame=((0.905, 0.035, 205), (0.225, 0.03, 210))),
    Theme("matcha", "Matcha", "Warm", (120, 0.012), (128, 0.1), frame=((0.915, 0.05, 118), (0.225, 0.025, 125))),
    Theme("fig", "Fig", "Warm", (335, 0.014), (345, 0.13), accent_light=(0.44, 0.79), frame=((0.915, 0.024, 335), (0.22, 0.035, 330))),
    Theme("denim", "Denim", "Warm", (255, 0.014), (50, 0.12), accent_light=(0.48, 0.79), frame=((0.895, 0.045, 255), (0.23, 0.05, 260))),
    Theme("titanium", "Titanium", "Work", (75, 0.005), (75, 0.012), accent_light=(0.36, 0.86), frame=((0.9, 0.006, 75), (0.2, 0.004, 75)), corners=0.7),
    Theme("ledger", "Ledger", "Work", (160, 0.008), (158, 0.09), frame=((0.925, 0.028, 155), (0.205, 0.022, 160)), ink=True, corners=0.7),
    Theme("index-tab", "Index Tab", "Work", (255, 0.012), (25, 0.17), frame=((0.915, 0.02, 255), (0.205, 0.025, 258)), ink=True, corners=0.7),
    Theme("night-shift", "Night Shift", "Work", (65, 0.01), (72, 0.12), frame=((0.92, 0.025, 75), (0.145, 0.012, 65)), deeper=0.055, corners=0.7),
    Theme("library", "Library", "Classic", (20, 0.01), (18, 0.14), accent_light=(0.38, 0.82), frame=((0.935, 0.014, 35), (0.2, 0.03, 18)), strong=True, titles="Sitka Heading"),
    Theme("fountain-pen", "Fountain Pen", "Classic", (165, 0.012), (162, 0.075), accent_light=(0.38, 0.82), frame=((0.945, 0.028, 162), (0.2, 0.025, 165)), strong=True, titles="Sitka Heading"),
    Theme("harbor", "Harbor", "Classic", (250, 0.014), (252, 0.1), accent_light=(0.38, 0.83), frame=((0.94, 0.026, 250), (0.2, 0.035, 252)), strong=True, titles="Sitka Heading"),
    Theme("large-print", "Large Print", "Classic", (0, 0), (255, 0.16), accent_light=(0.38, 0.83), frame=((0.97, 0, 0), (0.12, 0, 0)), ink=True, deeper=0.07, strong=True),
    sky("dark-glass", "Dark Glass", False, "#090B10", "#15181F", "#F4F6F9", "#BAC1CC", "#8FBCFF"),
    sky("light-glass", "Light Glass", True, "#D9E2EE", "#FFFFFF", "#13171E", "#454E5D", "#1C5CC8"),
    sky("midnight", "Midnight Aviation", False, "#040919", "#0C1738", "#EEF3FF", "#B0BDE2", "#FFC56E"),
    sky("deep-ocean", "Deep Ocean", False, "#021217", "#08272F", "#E8F7F7", "#A6C8CC", "#62E2D0"),
    sky("arctic", "Arctic", True, "#CFE3EC", "#F4FBFE", "#0D2430", "#385160", "#006384"),
    sky("sunset", "Sunset", False, "#190B1A", "#2D1729", "#FFF2EB", "#DFBCBB", "#FF9F70"),
)

STEPS = {
    "light": {"canvas": 0.955, "surface": 0.99, "raised": 0.998, "text": 0.22, "text2": 0.43, "text3": 0.48, "control": 0.56, "accent": 0.5, "tint": 0.99},
    "dark": {"canvas": 0.215, "surface": 0.275, "raised": 0.315, "text": 0.965, "text2": 0.79, "text3": 0.715, "control": 0.62, "accent": 0.78, "tint": 0.2},
}
STRONG = {"light": {"text": 0.16, "text2": 0.34, "text3": 0.38, "control": 0.5}, "dark": {"text": 0.985, "text2": 0.88, "text3": 0.84, "control": 0.72}}
MEANINGS = {"light": {"good": (23, 105, 57), "warn": (133, 86, 0), "bad": (180, 42, 36)},
            "dark": {"good": (92, 203, 139), "warn": (226, 176, 74), "bad": (255, 138, 128)}}


def find(id: str) -> Theme:
    return next((t for t in THEMES if t.id == id), THEMES[0])


def mode_of(theme: Theme, wanted: str) -> str:
    return theme.always or wanted


@functools.lru_cache(128)
def roles(id: str, mode: str) -> dict[str, Rgb]:
    """Every color role of a theme. Text roles are checked against all surfaces they can appear on."""
    t = find(id)
    mode = mode_of(t, mode)
    dark = mode == "dark"
    white, black = (255, 255, 255), (0, 0, 0)
    c: dict[str, Rgb] = {}
    if t.fixed:
        f = {k: parse(v) for k, v in t.fixed.items()}
        c.update(canvas=f["canvas"], tint=f["tint"], text=f["text"], text2=f["text2"], accent=f["accent"])
        c["surface"] = f["tint"]
        c["raised"] = mix(white, f["tint"], 0.06 if dark else 0.6)
        c["text3"] = mix(f["text2"], f["tint"], 0.86)
        c["control"] = mix(f["text2"], f["tint"], 0.6)
    else:
        s = {**STEPS[mode], **(STRONG[mode] if t.strong else {})}
        hue, chroma = t.gray
        for k in ("canvas", "surface", "raised", "text", "text2", "text3", "control"):
            ground = k in ("canvas", "surface", "raised")
            c[k] = oklch(s[k] - (t.deeper if dark and ground else 0), chroma * (0.35 if not dark and k in ("surface", "raised") else 1), hue)
        if t.frame:
            c["canvas"] = oklch(*t.frame[1 if dark else 0])
        c["accent"] = oklch(t.accent_light[1 if dark else 0] if t.accent_light else s["accent"], t.accent[1], t.accent[0])
        c["tint"] = oklch(s["tint"] - (t.deeper / 2 if dark else 0), chroma, hue)
    c.update(MEANINGS[mode])
    grounds = [c["surface"], c["raised"], c["tint"]]
    for k, ratio in (("text", 7), ("text2", 4.6), ("text3", 4.6), ("accent", 4.6), ("good", 4.6), ("warn", 4.6), ("bad", 4.6), ("control", 3.05)):
        for g in grounds:
            c[k] = readable(c[k], g, ratio)
    on_dark, on_light = oklch(0.19, t.gray[1], t.gray[0]), (253, 253, 253)
    ink = c["text"] if t.ink else c["accent"]
    c["ink"] = ink
    c["on_ink"] = on_light if contrast(on_light, ink) >= contrast(on_dark, ink) else on_dark
    c["on_accent"] = on_light if contrast(on_light, c["accent"]) >= contrast(on_dark, c["accent"]) else on_dark
    c["ink_hover"] = mix(white if dark else c["on_ink"], ink, 0.35 if dark else 0.14)
    c["ink_pressed"] = mix(c["on_ink"], ink, 0.16)
    c["hover"] = mix(c["text"], c["raised"], 0.07)
    c["pressed"] = mix(c["text"], c["raised"], 0.14)
    c["line"] = mix(c["text"], c["surface"], 0.1)
    c["disabled"] = mix(c["text"], c["surface"], 0.42)
    c["well"] = mix(black, c["surface"], 0.28 if dark else 0.05)
    return c


# --- preferences -----------------------------------------------------------
GLASS = {"angle": 140, "light": 80, "refraction": 75, "depth": 55, "dispersion": 35, "frost": 10, "splay": 25}
PRESETS = {
    "Standard": GLASS,
    "Crystal": {"angle": 135, "light": 100, "refraction": 100, "depth": 70, "dispersion": 70, "frost": 0, "splay": 45},
    "Water": {"angle": 160, "light": 70, "refraction": 85, "depth": 100, "dispersion": 15, "frost": 4, "splay": 90},
    "Ice": {"angle": 120, "light": 85, "refraction": 45, "depth": 40, "dispersion": 30, "frost": 60, "splay": 20},
}
ICONS = {"dusk": "Dusk", "day": "Daylight", "onyx": "Onyx", "blueprint": "Blueprint", "paper": "Cut Paper", "neon": "Neon Night"}


@dataclass
class Prefs:
    theme: str = "fjord"
    mode: str = "dark"  # dark, light
    surface: str = "glass"  # glass, frosted, solid
    clarity: str = "clear"  # clear, balanced, tinted
    footage_colors: bool = True  # the current frame colors the window behind the glass
    motion: bool = True
    sounds: bool = True  # drops and chimes for pressing, sliding and switching
    results: bool = True  # a chime when a job is done
    volume: int = 45
    icon: str = "dusk"
    glass: dict = field(default_factory=lambda: dict(GLASS))


def _file():
    from studio.storage.files import app_home
    return app_home() / "appearance.json"


def load() -> Prefs:
    p = Prefs()
    try:
        d = json.loads(_file().read_text(encoding="utf-8"))
        for f in fields(Prefs):
            if type(d.get(f.name)) is type(getattr(p, f.name)):
                setattr(p, f.name, d[f.name])
        p.glass = {k: int(min(360 if k == "angle" else 100, max(0, p.glass.get(k, v)))) for k, v in GLASS.items()}
    except (OSError, ValueError, TypeError, AttributeError):
        pass
    p.theme, p.icon = find(p.theme).id, p.icon if p.icon in ICONS else "dusk"
    p.volume = min(100, max(0, p.volume))
    return p


def save(p: Prefs) -> None:
    from studio.storage.files import write_json
    write_json(_file(), asdict(p))


prefs = Prefs()  # replaced by the stored ones in theme.apply()
