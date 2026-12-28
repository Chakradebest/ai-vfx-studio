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
    p = look.Prefs(theme="sunset", volume=20)
    look.save(p)
    assert look.load() == p
    (tmp_path / "a.json").write_text(json.dumps({"theme": "gone", "volume": 900, "mode": 3, "surface": "glass", "icon": "x"}))
    q = look.load()
    assert (q.theme, q.volume, q.mode, q.icon) == ("graphite", 100, "dark", "dusk")
    (tmp_path / "a.json").write_text("not json")
    assert look.load() == look.Prefs()


def test_sounds_start_softly_and_stay_low():
    for what in ("press", "pass", "select", "on", "off", "open", "flow", "done", "problem"):
        a = sounds.render(what)
        assert np.abs(a[:4]).max() < 1e-3 and np.abs(a[-4:]).max() < 2e-3, "no clicks"
        assert 0.03 < np.abs(a).max() < 0.6
        s, f = np.abs(np.fft.rfft(a.mean(1))), np.fft.rfftfreq(len(a), 1 / sounds.RATE)
        assert s[f > 2000].sum() < 0.01 * s.sum(), "nothing high or hissing"


def test_every_theme_looks_different():
    seen = {(c["canvas"], c["surface"], c["accent"]) for c in (look.roles(t.id, "dark") for t in look.THEMES)}
    assert len(seen) == len(look.THEMES)
