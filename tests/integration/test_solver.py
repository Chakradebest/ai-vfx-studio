"""Camera recovery against known trajectories. Tolerances are documented in docs/verification.md."""

import sys

import numpy as np
import pytest

from studio.core.errors import Cancelled, StudioError
from studio.core.transforms import umeyama
from studio.diagnostics.synthetic import object_mask
from studio.jobs.context import JobContext
from studio.media.images import write_png
from studio.media.stream import FrameStream
from studio.tracking.klt import CpuTracker, make_tracker
from studio.tracking.pipeline import TrackSettings, run_tracking
from studio.tracking.solver import INTERPOLATED, UNSOLVED, Solve, SolveSettings
from studio.tracking.solver import solve as solve_
from studio.tracking.store import TrackStore
from tests.fixtures.clips import clip, errors, media, run

FOCAL, POSITION, ROTATION, RMS = 0.02, 0.005, 0.15, 0.6


def check(s, sc, focal=FOCAL, position=POSITION, rotation=ROTATION, rms=RMS):
    e = errors(s, sc)
    assert s.meta["metrics"]["solved_ratio"] == 1.0
    assert s.meta["metrics"]["rms_px"] < rms
    assert e["focal"] < focal, e
    assert e["rotation_deg"] < rotation, e
    if "position" in e:
        assert e["position"] < position, e
    return e


@pytest.mark.parametrize("kind,focal,kw", [("walk", 820, {}), ("walk", 560, {}), ("orbit", 1300, {"k1": -0.12}), ("dolly", 700, {}), ("walk", 1700, {})],
                         ids=["walk", "wide", "orbit_distorted", "dolly", "tele_flat"])
def test_moving_camera(tmp_path, kind, focal, kw):
    s, sc, m, _ = run(tmp_path, kind, 60, focal, **kw)
    # Through a long lens a small turn and a small sidestep look almost alike, so rotation is less certain.
    check(s, sc, rotation=0.3 if focal == 1700 else ROTATION)
    assert m["kind"] == "free"
    if kw.get("k1"):
        assert s.k.k1 == pytest.approx(kw["k1"], abs=0.015)


def test_known_focal_is_kept(tmp_path):
    s, sc, m, _ = run(tmp_path, settings=SolveSettings(focal_mode="fixed", focal_px=820, distortion="none"))
    assert s.k.fx == 820 and m["focal_confidence"] == "given"
    check(s, sc)


def test_lens_profile_carries_over_to_another_shot(tmp_path):
    from studio.calibration import profiles
    from studio.tracking.solver import camera_settings
    a, _, _, _ = run(tmp_path / "a", "orbit", focal=1300, k1=-0.12)
    profiles.save("Test lens", a.k, 36.0)
    cam = {"mode": "auto", "sensor_width_mm": 23.5, "distortion": "auto"}
    profiles.apply(cam, "Test lens")
    s, sc, m, _ = run(tmp_path / "b", "walk", focal=1300, k1=-0.12, settings=SolveSettings(**camera_settings(cam, 960, {})))
    assert s.k.fx == pytest.approx(a.k.fx, rel=1e-4) and s.k.k1 == pytest.approx(a.k.k1) and m["focal_confidence"] == "given"
    check(s, sc, rotation=0.3)  # a profile passes on the small error of the shot it was measured in
    profiles.apply(cam, None)
    assert "known_distortion" not in cam and cam["mode"] == "auto"


def test_zoom(tmp_path):
    s, sc, m, _ = run(tmp_path, zoom=1.35, settings=SolveSettings(focal_mode="zoom"))
    assert m["zoom"] and np.abs(s.focal / sc.focal - 1).max() < 0.03
    check(s, sc, focal=0.03, position=0.01)


def test_tripod_pan_and_static_camera(tmp_path):
    s, sc, m, ctx = run(tmp_path / "p", "pan")
    assert m["kind"] == "tripod" and "low_parallax" in [w["code"] for w in ctx.warnings]
    check(s, sc, focal=0.01)
    s, sc, m, ctx = run(tmp_path / "s", "static")
    assert m["kind"] == "static" and m["focal_confidence"] == "unknown"


def test_moving_object_is_rejected_and_mask_rescues_the_hard_case(tmp_path):
    s, sc, m, _ = run(tmp_path / "a", dynamic=True)
    check(s, sc, focal=0.03, position=0.02, rotation=0.5)
    _, sc2, m2, ctx = run(tmp_path / "b", "dolly", focal=700, dynamic=True)
    assert m2["metrics"]["quality"] != "good", "a dominated shot must not claim a good solve"

    def mask(f, w, h):
        import cv2
        a = cv2.resize(object_mask(sc2, f, "mover"), (w, h))
        return 255 - cv2.dilate(a, np.ones((9, 9), np.uint8))
    s3, sc3, m3, _ = run(tmp_path / "c", "dolly", focal=700, dynamic=True, mask_fn=mask)
    check(s3, sc3, focal=0.05, position=0.01, rotation=0.3)


def test_no_texture_fails_clearly(tmp_path):
    import subprocess

    from studio.media.ffmpeg import tool
    from studio.tracking.solver import solve
    f = tmp_path / "blank.mp4"
    subprocess.run([tool("ffmpeg"), "-v", "error", "-f", "lavfi", "-i", "color=gray:s=960x540:r=30:d=2,noise=alls=3:allf=t", "-crf", "12", str(f)], check=True)
    info, pts = media(f)
    run_tracking(info, pts, 0, 59, TrackSettings(device="cpu"), tmp_path / "t")
    with pytest.raises(StudioError) as e:
        solve(TrackStore(tmp_path / "t"), info, pts, 0, 59, SolveSettings(), tmp_path / "s")
    assert e.value.code in ("few_tracks", "solve_failed") and e.value.hint


def test_low_texture_with_contrast_enhancement(tmp_path):
    s, sc, _, _ = run(tmp_path, contrast=0.25, track=TrackSettings(device="cpu", enhance=True))
    check(s, sc, focal=0.05, position=0.02, rotation=0.5, rms=1.0)


def test_high_frame_rate_is_interpolated_and_checked(tmp_path):
    s, sc, m, _ = run(tmp_path, n=160, fps=240)
    assert m["tracking"]["step"] == 4
    assert (s.status == INTERPOLATED).sum() > 80 and not (s.status == UNSOLVED).any()
    check(s, sc)


def test_fast_sections_get_extra_solving(tmp_path):
    p, sc = clip("walk", 160, fps=240)
    info, pts = media(p)
    run_tracking(info, pts, 0, 159, TrackSettings(device="cpu", track_fps=20), tmp_path / "t")
    from studio.tracking.solver import Solve, solve
    ctx = JobContext()
    solve(TrackStore(tmp_path / "t"), info, pts, 0, 159, SolveSettings(), tmp_path / "s", ctx)
    s = Solve(tmp_path / "s")
    if "Solving fast sections" in ctx.timings:
        assert (s.status == INTERPOLATED).sum() < 140
    check(s, sc)


def test_scene_cut_is_found(tmp_path):
    import subprocess

    from studio.media.ffmpeg import tool
    a, _ = clip("walk", 60)
    b, _ = clip("dolly", 60, 700)
    out = tmp_path / "cut.mp4"
    subprocess.run([tool("ffmpeg"), "-v", "error", "-i", str(b), "-i", str(a), "-filter_complex",
                    "[0:v]trim=end_frame=25,negate,setpts=PTS-STARTPTS[x];[1:v]setpts=PTS-STARTPTS[y];[x][y]concat=n=2:v=1", "-crf", "12", str(out)], check=True)
    info, pts = media(out)
    ctx = JobContext()
    run_tracking(info, pts, 0, 84, TrackSettings(device="cpu"), tmp_path / "t", ctx)
    st = TrackStore(tmp_path / "t")
    assert st.cuts.tolist() == [25]
    from studio.tracking.solver import solve
    m = solve(st, info, pts, 0, 84, SolveSettings(), tmp_path / "s", ctx)
    assert "scene_cuts" in [w["code"] for w in ctx.warnings]
    assert m["metrics"]["solved_ratio"] == pytest.approx(60 / 85, abs=0.03)


def test_cancel_and_resume_give_the_same_tracks(tmp_path, monkeypatch):
    import studio.tracking.pipeline as pl
    monkeypatch.setattr(pl, "CHUNK", 10)
    info, pts = media(clip("walk", 60)[0])
    s = TrackSettings(device="cpu")
    run_tracking(info, pts, 0, 59, s, tmp_path / "full")
    ctx = JobContext(lambda e: ctx.cancel_event.set() if e.get("frame", 0) >= 33 else None)
    with pytest.raises(Cancelled):
        run_tracking(info, pts, 0, 59, s, tmp_path / "part", ctx)
    assert not TrackStore.exists(tmp_path / "part") and (tmp_path / "part/state.npz").exists()
    m = run_tracking(info, pts, 0, 59, s, tmp_path / "part")
    assert m["resumed_at"] >= 30
    a, b = TrackStore(tmp_path / "full"), TrackStore(tmp_path / "part")
    if sys.platform == "darwin":  # OpenCV's flow is not bit for bit repeatable on Apple processors, not even without an interruption
        assert abs(len(a.track) - len(b.track)) < 0.01 * len(a.track) and abs(a.meta["tracks"] - b.meta["tracks"]) < 0.02 * a.meta["tracks"]
        return
    np.testing.assert_array_equal(a.track, b.track)
    np.testing.assert_allclose(a.xy, b.xy, atol=1e-3)


@pytest.mark.gpu
@pytest.mark.parametrize("device", ["cuda", "hybrid"])
def test_gpu_trackers_agree_with_cpu(device):
    try:
        g = make_tracker(device)
    except StudioError:
        pytest.skip("no CUDA")
    from studio.media.stream import FrameStream
    info, pts = media(clip("walk", 60)[0])
    f = [i for _, i in FrameStream(info, pts, 0, 1)]
    c = CpuTracker()
    for t in (c, g):
        t.set_frame(f[0])
    p = c.detect(None, 300, np.zeros((0, 2)), 10)
    for t in (c, g):
        t.set_frame(f[1])
    a, oka, _ = c.track(p)
    b, okb, _ = g.track(p)
    both = oka & okb
    assert both.mean() > 0.9 and np.median(np.linalg.norm(a[both] - b[both], axis=1)) < 0.05
    q = g.detect(None, 300, np.zeros((0, 2)), 10)
    assert len(q) > 200


def test_long_shot_is_solved_in_parts_and_joined(tmp_path, monkeypatch):
    import studio.tracking.solver as sv
    monkeypatch.setattr(sv, "WINDOW", 30)
    monkeypatch.setattr(sv, "OVERLAP", 12)
    used = []
    real = sv._solve_windows
    monkeypatch.setattr(sv, "_solve_windows", lambda *a: used.append(1) or real(*a))
    s, sc, m, _ = run(tmp_path, n=160, settings=SolveSettings(keyframe_density=8.0))
    assert used and m["metrics"]["keyframes_registered"] > 50
    check(s, sc)


def test_broken_gpu_kernels_fall_back_to_the_cpu(monkeypatch):
    k = pytest.importorskip("studio.gpu.klt_kernels")

    def broken(*a, **kw):
        raise RuntimeError("compiler")
    monkeypatch.setattr(k.GpuKlt, "pyramid", broken)
    assert make_tracker("auto").name == "cpu"
    if k.wp.is_cuda_available():
        with pytest.raises(StudioError):
            make_tracker("cuda")


def test_point_refinement_recovers_known_points():
    from studio.calibration.resection import refine_points
    from studio.core.camera import Intrinsics
    from studio.diagnostics.synthetic import camera_path
    rng = np.random.default_rng(0)
    k = Intrinsics.simple(960, 540, 820, k1=-0.1)
    r, t = camera_path("walk", 20)
    x = rng.uniform([-2, -1, 4], [2, 1, 8], (50, 3))
    idx, pi = (a.ravel() for a in np.meshgrid(np.arange(20), np.arange(50)))
    uv = np.array([k.project(r[i], t[i], x[p]) for i, p in zip(idx, pi)])
    got = refine_points(k, r, t, idx, pi, x + rng.normal(0, 0.05, x.shape), uv, iterations=10)
    np.testing.assert_allclose(got, x, atol=1e-4)


@pytest.mark.parametrize("mode", ["auto", "off"])
def test_rolling_shutter_is_measured_and_corrected(tmp_path, mode):
    """Rows of one 60 fps frame come from four moments of a 240 fps render, like a slow phone sensor."""
    p, sc = clip("walk", 160, fps=240)
    info, pts = media(p)
    band = info["height"] // 4
    rows, n = [], 0
    for f, img in FrameStream(info, pts, 0, 159, pix="rgb24"):
        rows.append(img[band * (f % 4):band * (f % 4 + 1)])
        if len(rows) == 4:
            write_png(tmp_path / f"rs_{n:04d}.png", np.concatenate(rows))
            rows, n = [], n + 1
    info, pts = media(tmp_path / "rs_0000.png")
    run_tracking(info, pts, 0, n - 1, TrackSettings(device="cpu"), tmp_path / "t")
    m = solve_(TrackStore(tmp_path / "t"), info, pts, 0, n - 1, SolveSettings(rolling_shutter=mode if mode == "off" else "path"), tmp_path / "s", JobContext())
    s = Solve(tmp_path / "s")
    gc = -np.einsum("nji,nj->ni", sc.r_wc, sc.t_wc)
    truth = (gc[1::4] + gc[2::4])[:n] / 2
    k, r, t = umeyama(s.centers, truth)
    e = np.linalg.norm(k * s.centers @ r.T + t - truth, axis=1).max() / np.linalg.norm(np.diff(truth, axis=0), axis=1).sum()
    if mode == "off":
        assert m["metrics"]["readout"] == 0
    else:
        assert 0.6 < m["metrics"]["readout"] < 1.2
        assert e < 0.005 and abs(s.focal[0] / sc.k.fx - 1) < 0.02, (e, s.focal[0])


def test_global_shutter_is_left_alone(tmp_path):
    _, _, m, _ = run(tmp_path)
    assert m["metrics"]["readout"] == 0
