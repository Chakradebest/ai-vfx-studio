import subprocess

import numpy as np
import pytest

from studio.core.errors import StudioError
from studio.media.ffmpeg import hw_decoders, tool
from studio.media.images import write_exr, write_png
from studio.media.probe import probe
from studio.media.scrub import FrameServer
from studio.media.stream import FrameStream, fit_size
from tests.fixtures.clips import clip, media

N = 48


def coded(n, w=320, h=192):
    """Frame that carries its own number as 8 big black or white blocks."""
    img = np.full((h, w, 3), 90, np.uint8)
    for b in range(8):
        img[40:120, 10 + b * 38:40 + b * 38] = 235 if n >> b & 1 else 20
    return img


def decode(img):
    g = img if img.ndim == 2 else img.mean(2)
    s = g.shape[1] / 320
    if g.dtype == np.uint16 or g.max() > 256:
        g = g / 257
    return sum(1 << b for b in range(8) if g[int(80 * s), int((25 + b * 38) * s)] > 128)


def make(path, args, vf=None):
    p = subprocess.Popen([tool("ffmpeg"), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "320x192", "-r", "24", "-i", "-",
                          *(["-vf", vf] if vf else []), *args, str(path)], stdin=subprocess.PIPE)
    for i in range(N):
        p.stdin.write(coded(i).tobytes())
    p.stdin.close()
    assert p.wait() == 0
    return path


FORMATS = {
    "h264.mp4": ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-g", "20", "-bf", "3"],
    "h265.mov": ["-c:v", "libx265", "-pix_fmt", "yuv420p", "-x265-params", "log-level=error:keyint=20", "-tag:v", "hvc1"],
    "h265_10bit.mkv": ["-c:v", "libx265", "-pix_fmt", "yuv420p10le", "-x265-params", "log-level=error"],
    "prores.mov": ["-c:v", "prores_ks", "-profile:v", "2", "-pix_fmt", "yuv422p10le"],
}


@pytest.mark.parametrize("name", FORMATS)
def test_every_reader_returns_the_right_frame(tmp_path, name):
    info, pts = media(make(tmp_path / name, FORMATS[name]))
    assert info["frame_count"] == N and not info["vfr"] and info["fps"] == pytest.approx(24, abs=0.01)
    for hw in ("off", "auto"):
        for a, b, step in ((0, N - 1, 1), (7, 40, 1), (21, 47, 4)):
            got = [(i, decode(g)) for i, g in FrameStream(info, pts, a, b, step, hw=hw)]
            assert got == [(i, i) for i in range(a, b + 1, step)], (hw, a, step)
    srv = FrameServer(info, pts)
    for i in (0, 30, 29, 28, 5, 47, 46, 12, 13, 14):
        assert decode(srv.get(i)) == i
    srv.close()


def test_rotation_is_applied_everywhere(tmp_path):
    src = make(tmp_path / "a.mp4", FORMATS["h264.mp4"])
    rot = tmp_path / "rot.mp4"
    subprocess.run([tool("ffmpeg"), "-v", "error", "-display_rotation", "-90", "-i", str(src), "-c", "copy", str(rot)], check=True)
    info, pts = media(rot)
    assert (info["width"], info["height"], info["rotation"]) == (192, 320, 90)
    want = np.rot90(coded(9), 3)
    for hw in ("off", "auto"):
        _, img = next(iter(FrameStream(info, pts, 9, 9, pix="rgb24", hw=hw)))
        assert img.shape == want.shape and np.abs(img.astype(int) - want).mean() < 8
    srv = FrameServer(info, pts)
    assert np.abs(srv.get(9).astype(int) - want).mean() < 8
    srv.close()


def test_variable_frame_rate_keeps_times(tmp_path):
    p = make(tmp_path / "v.mkv", ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-fps_mode", "passthrough"], "setpts='(N+if(gt(N,20),N-20,0))/24/TB'")
    info, pts = media(p)
    assert info["vfr"] and info["frame_count"] == N
    assert pts[40] - pts[0] == pytest.approx(60 / 24, abs=0.01)
    assert [decode(g) for _, g in FrameStream(info, pts, 18, 26)] == list(range(18, 27))


def test_image_sequences(tmp_path):
    for i in range(6):
        write_png(tmp_path / f"shot_{i + 100:04d}.png", coded(i))
        lin = (coded(i) / 255.0) ** 2.2
        (tmp_path / "exr").mkdir(exist_ok=True)
        write_exr(tmp_path / "exr" / f"s.{i:03d}.exr", {c: lin[..., k] for k, c in enumerate("RGB")})
    for src in (tmp_path / "shot_0100.png", tmp_path / "exr"):
        info, pts = media(src)
        assert info["kind"] == "sequence" and info["frame_count"] == 6
        assert [decode(g) for _, g in FrameStream(info, pts, 1, 5, 2)] == [1, 3, 5]


def test_unreadable_files_explain_themselves(tmp_path):
    f = tmp_path / "bad.mp4"
    f.write_bytes(b"not a video")
    with pytest.raises(StudioError) as e:
        probe(f)
    assert e.value.hint
    with pytest.raises(StudioError):
        probe(tmp_path / "missing.mov")


def test_truncated_video_is_reported(tmp_path):
    src = make(tmp_path / "a.mkv", ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-g", "8", "-crf", "5"])
    info, pts = media(src)
    data = src.read_bytes()
    src.write_bytes(data[:len(data) // 2])
    with pytest.raises(StudioError) as e:
        list(FrameStream(info, pts, 0, N - 1))
    assert e.value.code in ("decode_incomplete", "decode_failed")


def test_proxy_has_the_same_frames(tmp_path):
    from studio.media.proxy import make_proxy
    info, pts = media(make(tmp_path / "a.mp4", FORMATS["h264.mp4"]))
    r = make_proxy(info, pts, tmp_path / "p.mp4", 160)
    assert r["frames"] == N
    i2, p2 = media(tmp_path / "p.mp4")
    assert i2["frame_count"] == N
    assert [decode(g) for _, g in FrameStream(i2, p2, 0, N - 1, 5)] == list(range(0, N, 5))


@pytest.mark.gpu
def test_hardware_decoder_is_really_used(tmp_path):
    if "cuda" not in hw_decoders():
        pytest.skip("no NVDEC")
    info, pts = media(make(tmp_path / "a.mp4", FORMATS["h264.mp4"]))
    s = FrameStream(info, pts, 0, N - 1)
    assert len(list(s)) == N and s.decoder == "cuda"


def test_fit_size():
    assert fit_size(3840, 2160, 1280) == (1280, 720) and fit_size(640, 360, 1280) == (640, 360) and fit_size(1080, 1920, 960) == (540, 960)


def test_a_hardware_decoder_that_stops_is_replaced():
    """Seen on a busy Mac: the decoder ended after 8 of 60 frames. The rest must come from the processor, without a gap or a repeat."""
    path, _ = clip("walk", 60)
    info, pts = media(path)
    want = dict(FrameStream(info, pts, 3, 57, 2, (320, 180), "gray", "off"))
    s = FrameStream(info, pts, 3, 57, 2, (320, 180), "gray", "off")
    real = s._args

    def breaks(hw, done=0):
        a = real("software", done)
        if hw == "weak":
            a[a.index("-frames:v") + 1] = "8"
        return a
    s._args, s._candidates = breaks, ["weak", "software"]
    got = list(s)
    assert [f for f, _ in got] == list(want) and s.decoder == "software" and "8 frames" in s.fallback_reason
    assert all(np.array_equal(i, want[f]) for f, i in got)
