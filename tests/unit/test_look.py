import json

import numpy as np
import pytest

from studio.app import look, sounds


@pytest.mark.parametrize("mode", ["dark", "light"])
def test_every_theme_is_readable(mode):
    for t in look.THEMES:
        c = look.roles(t.id, mode)
        for ground in ("surface", "raised", "tint"):
            for role, ratio in (("text", 7), ("text2", 4.5), ("text3", 4.5), ("accent", 4.5), ("good", 4.5), ("warn", 4.5), ("bad", 4.5), ("control", 3)):
                assert look.contrast(c[role], c[ground]) >= ratio, (t.id, role, ground)
        assert look.contrast(c["on_ink"], c["ink"]) >= 4.5 and look.contrast(c["on_accent"], c["accent"]) >= 4.5, t.id
    assert len({t.id for t in look.THEMES}) == len(look.THEMES) == 31


def test_preferences_survive_a_restart_and_bad_files(tmp_path, monkeypatch):
    monkeypatch.setattr(look, "_file", lambda: tmp_path / "a.json")
    p = look.Prefs(theme="sunset", volume=20, glass={**look.GLASS, "frost": 60})
    look.save(p)
    assert look.load() == p
    (tmp_path / "a.json").write_text(json.dumps({"theme": "gone", "volume": 900, "mode": 3, "glass": {"frost": -5}, "icon": "x"}))
    q = look.load()
    assert (q.theme, q.volume, q.mode, q.icon, q.glass["frost"]) == ("fjord", 100, "dark", "dusk", 0)
    (tmp_path / "a.json").write_text("not json")
    assert look.load() == look.Prefs()


def test_sounds_start_softly_and_stay_low():
    for what in ("press", "pass", "select", "on", "off", "open", "flow", "done", "problem"):
        a = sounds.render(what)
        assert np.abs(a[:4]).max() < 1e-3 and np.abs(a[-4:]).max() < 2e-3, "no clicks"
        assert 0.03 < np.abs(a).max() < 0.6
        s, f = np.abs(np.fft.rfft(a.mean(1))), np.fft.rfftfreq(len(a), 1 / sounds.RATE)
        assert s[f > 2000].sum() < 0.01 * s.sum(), "nothing high or hissing"


def test_glass_bends_the_edge_and_leaves_the_middle(monkeypatch):
    from studio.app.glass import needed_tint, refract, travel_at
    monkeypatch.setattr(look, "prefs", look.Prefs(glass={**look.GLASS, "frost": 0, "splay": 0, "dispersion": 0}))
    img = np.dstack([np.minimum(np.arange(400), 255).astype(np.uint8)[None].repeat(200, 0)] * 3)
    out = refract(img, 20)
    np.testing.assert_array_equal(out[80:120, 150:240], img[80:120, 150:240])
    assert int(out[100, 4, 0]) > int(img[100, 4, 0]) + 20, "the edge shows what lies further in"
    c = look.roles("fjord", "dark")
    for ground in (0, 255):
        t = needed_tint(np.full((30, 30, 3), ground, np.uint8), c, ("text", "text2"), 0.3)
        assert look.contrast(c["text2"], look.mix(c["tint"], (ground,) * 3, t)) >= 4.5
    place, speed = travel_at(0, 100, 0, 1.5)
    assert abs(place - 100) < 0.1 and abs(speed) < 1
