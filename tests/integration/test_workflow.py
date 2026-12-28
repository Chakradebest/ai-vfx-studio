"""The complete path a user takes, through the same services and worker process the application uses."""

import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from studio.ai.models import is_installed
from studio.compositing.matte import MaskFiles, mask_size
from studio.core.errors import Cancelled, StudioError
from studio.diagnostics.synthetic import object_mask
from studio.jobs.context import JobContext
from studio.jobs.services import JOBS, apply_result, load_media
from studio.media.images import read_exr, read_gray
from studio.schemas import exchange
from studio.storage.project import Project
from tests.fixtures.clips import clip


def do(p, job, q=None, ctx=None):
    ctx = ctx or JobContext()
    r = JOBS[job](p, q or {}, ctx)
    apply_result(p, r)
    return r


def iou(a, b):
    a, b = a > 127, b > 127
    return (a & b).sum() / max(1, (a | b).sum())


@pytest.fixture(scope="module")
def solved(tmp_path_factory):
    path, sc = clip("orbit", 60, 1300.0, k1=-0.12)
    p = Project.create(tmp_path_factory.mktemp("projects with space"), "Schöner Shot")
    do(p, "import_media", {"path": str(path)})
    do(p, "solve")
    x = p.new_layer("Wall")
    m = cv2.resize(object_mask(sc, 30, "wall"), mask_size(p.media), interpolation=cv2.INTER_NEAREST)
    MaskFiles(p, x.id).write(30, m, key=True)
    do(p, "mask_propagate", {"layer": x.id, "engine": "classic"})
    return p, sc, x.id


def test_classic_masks_follow_the_object(solved):
    p, sc, lid = solved
    f = MaskFiles(p, lid)
    assert len(f.frames()) == 60
    for n in (0, 15, 45, 59):
        assert iou(f.read(n), cv2.resize(object_mask(sc, n, "wall"), mask_size(p.media), interpolation=cv2.INTER_NEAREST)) > 0.84  # the AI models reach 0.97 here


def test_correction_wins_and_cancel_resumes(solved):
    p, sc, _ = solved
    x = p.new_layer("Crate")
    f = MaskFiles(p, x.id)
    f.write(0, cv2.resize(object_mask(sc, 0, "crate"), mask_size(p.media), interpolation=cv2.INTER_NEAREST), key=True)
    ctx = JobContext(lambda e: ctx.cancel_event.set() if e.get("frame", 0) >= 30 else None)
    with pytest.raises(Cancelled):
        do(p, "mask_propagate", {"layer": x.id, "engine": "classic"}, ctx)
    n = len(f.frames())
    assert 25 <= n < 60
    stamp = f.raw_path(5).stat().st_mtime_ns
    do(p, "mask_propagate", {"layer": x.id, "engine": "classic"})
    assert len(f.frames()) == 60 and f.raw_path(5).stat().st_mtime_ns == stamp, "finished frames must be kept"
    fix = np.zeros_like(f.read(20))
    fix[:50] = 255
    f.write(20, fix, key=True)
    np.testing.assert_array_equal(f.read(20), fix)
    do(p, "mask_propagate", {"layer": x.id, "engine": "classic"})
    np.testing.assert_array_equal(f.read(20), fix)
    assert f.raw_path(5).stat().st_mtime_ns != stamp, "a correction must trigger new propagation"
    p.data["layers"] = [q for q in p.data["layers"] if q["id"] != x.id]


def test_export_is_complete_and_consistent(solved, tmp_path):
    p, sc, lid = solved
    p.data["export"]["frame_start"] = 1001
    r = do(p, "export", {"target": str(tmp_path / "out")})
    man, root = exchange.load(str(tmp_path / "out"))
    assert man["timing"]["frame_start"] == 1001 and r["export"]["frames"] == 60
    assert man["distortion"]["removed_from_plate"] and man["plate"]["kind"] == "movie"
    from tests.fixtures.clips import media
    assert media(Path(root) / man["plate"]["path"])[0]["frame_count"] == 60
    # Reference pixels come from an independent path: raw matrices and intrinsics of the manifest.
    c = man["camera"]
    with np.load(Path(root) / c["file"]) as z:
        mw = z["matrix_world"]
    with np.load(Path(root) / man["reference"]) as z:
        f, x, uv = z["frame"], z["xyz"], z["uv"]
    pc = np.einsum("nij,nj->ni", np.linalg.inv(mw[f - 1001]), np.c_[x, np.ones(len(x))])
    got = np.stack([c["cx"] - c["fx"] * pc[:, 0] / pc[:, 2], c["cy"] + c["fy"] * pc[:, 1] / pc[:, 2]], 1)
    assert np.abs(got - uv).max() < 1e-6
    # The exported mask is in the undistorted image, at full size.
    m = man["masks"][0]
    img = read_gray(Path(root) / m["pattern"].replace("{frame:06d}", "001031"))
    assert img.shape == (540, 960) and m["depth_mode"] == "distance"
    d = np.load(Path(root) / m["distance_file"])
    s = np.linalg.norm(np.array(man["scene"]["solver_to_scene"])[:3, 0])
    from studio.core.transforms import umeyama
    from studio.tracking.solver import Solve
    sv = Solve(p.solve_dir(p.data["active_solve"]))
    k, _, _ = umeyama(sv.centers, -np.einsum("nji,nj->ni", sc.r_wc, sc.t_wc))
    true = (np.array([0.55, 0.35, 4.2]) @ sc.r_wc[30].T + sc.t_wc[30])[2]
    assert d[30] / s * k == pytest.approx(true, rel=0.05), "layer distance must match the real wall"
    assert man["occluders"], "a flat wall must give occluder geometry"
    assert set(read_exr(Path(root) / "lens/undistort.exr")) == {"R", "G", "B"}
    p.data["export"]["frame_start"] = 1


def test_reexport_keeps_user_files_and_drops_old_frames(solved, tmp_path):
    p, _, lid = solved
    out = tmp_path / "out"
    do(p, "export", {"target": str(out)})
    (out / "my scene.blend").write_bytes(b"mine")
    p.data["range"] = [0, 39]
    try:
        do(p, "export", {"target": str(out)})
    finally:
        p.data["range"] = None
    assert (out / "my scene.blend").read_bytes() == b"mine"
    assert len(list((out / "masks" / lid).glob("*.png"))) == 40
    other = tmp_path / "photos"
    other.mkdir()
    (other / "a.jpg").write_bytes(b"1")
    with pytest.raises(StudioError) as e:
        do(p, "export", {"target": str(other)})
    assert e.value.code == "export_folder" and (other / "a.jpg").exists()


def test_png_plate_and_disabled_tracks(solved, tmp_path):
    p, _, _ = solved
    p.data["export"].update(plate="png", include=["plate"])
    try:
        do(p, "export", {"target": str(tmp_path / "o")})
        assert sorted(f.stem for f in (tmp_path / "o/plate").glob("*.png"))[:2] == ["000001", "000002"]
    finally:
        p.data["export"].update(plate="auto", include=["camera", "points", "plate", "masks", "depth", "occluders"])


def test_user_point_and_point_removal_reach_the_solver(solved):
    p, sc, _ = solved
    from studio.tracking.solver import Solve
    from studio.tracking.store import TrackStore
    keep = p.data["active_solve"]
    st = TrackStore(p.path("cache", "track", p.data["tracks"]))
    s0 = Solve(p.solve_dir(keep))
    tid = int(s0.point_ids[np.argmax(s0.length)])
    fr, xy = st.history(tid)
    do(p, "track_point", {"frame": int(fr[0]), "x": float(xy[0, 0]), "y": float(xy[0, 1])})
    p.data["track_edits"]["disabled"] = [tid]
    do(p, "solve")
    s1 = Solve(p.solve_dir(p.data["active_solve"]))
    assert tid not in s1.point_ids and (s1.point_ids >= 10_000_000).any()
    assert len(p.data["solves"]) == 2
    p.data["track_edits"] = {"disabled": [], "added": [], "key": p.data["tracks"]}
    from studio.jobs.services import activate_solve
    activate_solve(p, keep)


def test_source_footage_is_never_changed(solved):
    p, _, _ = solved
    from studio.storage.files import fingerprint
    assert fingerprint(p.media_path()) == p.media["fingerprint"]


@pytest.mark.models
def test_ai_masks_and_depth(solved, tmp_path):
    if not (is_installed("edgetam") and is_installed("depth-anything-v2-small")):
        pytest.skip("the models are not there: scripts/fetch_models.py")
    p, sc, lid = solved
    gt = lambda n: cv2.resize(object_mask(sc, n, "wall"), mask_size(p.media), interpolation=cv2.INTER_NEAREST)  # noqa: E731
    x = p.new_layer("SAM wall")
    ys, xs = np.nonzero(gt(30))
    h, w = gt(30).shape
    r = do(p, "mask_predict", {"layer": x.id, "frame": 30, "engine": "edgetam", "points": [[xs.mean() / w, ys.mean() / h, 1]], "box": None})
    m = read_gray(r["preview"]["path"])
    assert iou(m, gt(30)) > 0.9
    MaskFiles(p, x.id).write(30, m, key=True)
    # A second layer goes along in the same pass, and starts on another frame.
    crate = lambda n: cv2.resize(object_mask(sc, n, "crate"), mask_size(p.media), interpolation=cv2.INTER_NEAREST)  # noqa: E731
    y = p.new_layer("AI crate")
    MaskFiles(p, y.id).write(36, crate(36), key=True)
    do(p, "mask_propagate", {"layers": [x.id, y.id], "engine": "edgetam"})
    assert min(iou(MaskFiles(p, x.id).read(n), gt(n)) for n in (0, 15, 45, 59)) > 0.95
    assert min(iou(MaskFiles(p, y.id).read(n), crate(n)) for n in (24, 40, 59)) > 0.85
    assert (MaskFiles(p, y.id).read(0) > 127).mean() < 0.004, "the crate is not in the picture yet"
    p.data["layers"] = [q for q in p.data["layers"] if q["id"] != y.id]
    d = do(p, "depth", {"preset": "preview"})["depth"]["meta"]
    assert d["aligned"] and d["relative_error"] < 0.1
    do(p, "export", {"target": str(tmp_path / "o")})
    man, root = exchange.load(str(tmp_path / "o"))
    z = read_exr(Path(root) / "depth/000031.exr")["Y"]
    m = cv2.resize(read_gray(Path(root) / f"masks/{lid}/000031.png"), z.shape[::-1])
    dist = np.load(Path(root) / f"data/distance_{lid}.npy")[30]
    assert np.median(z[m > 200]) == pytest.approx(dist, rel=0.12), "AI depth must agree with solved distance on the wall"
    p.data["layers"] = [q for q in p.data["layers"] if q["id"] != x.id]
    p.data["depth"]["active"] = None


def test_missing_ai_is_explained(solved, monkeypatch):
    import studio.ai.models as gm
    p, _, _ = solved
    monkeypatch.setattr(gm, "models_dir", lambda: Path("nowhere"))
    monkeypatch.setattr(gm, "BUNDLED", Path("nowhere"))
    with pytest.raises(StudioError) as e:
        do(p, "depth")
    assert e.value.code == "model_missing" and "MB" in e.value.hint
    from studio.segmentation.propagate import make_engine
    assert make_engine("auto").id == "classic"


def test_missing_ffmpeg_is_explained(monkeypatch):
    from studio.media import ffmpeg
    monkeypatch.setattr(ffmpeg.shutil, "which", lambda n, path=None: None)
    monkeypatch.delenv("VFX_STUDIO_FFMPEG", raising=False)
    ffmpeg.tool.cache_clear()
    try:
        assert "imageio_ffmpeg" in ffmpeg.tool("ffmpeg")  # the bundled copy
        ffmpeg.tool.cache_clear()
        monkeypatch.setitem(sys.modules, "imageio_ffmpeg", None)
        with pytest.raises(StudioError) as e:
            ffmpeg.tool("ffmpeg")
        assert "Install FFmpeg" in e.value.hint
    finally:
        ffmpeg.tool.cache_clear()


@pytest.mark.parametrize("program", ["python", "pythonw"])  # the launcher and the packaged app have no console
def test_worker_process_protocol(solved, tmp_path, program):
    p, _, _ = solved
    p.save()
    exe = Path(sys.executable).with_name(program + Path(sys.executable).suffix)
    if not exe.exists():
        pytest.skip("Windows only")
    w = subprocess.Popen([str(exe), "-m", "studio.jobs.worker"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                         cwd=Path(__file__).resolve().parents[2], env=os.environ, encoding="utf-8")
    try:
        assert json.loads(w.stdout.readline())["type"] == "ready"
        jobs = [{"id": "a", "job": "track", "project": str(p.root), "params": {}}, {"id": "b", "job": "depth", "project": str(tmp_path), "params": {}},
                {"id": "d", "job": "solve", "project": str(p.root), "params": {}},
                {"id": "c", "job": "track", "project": str(p.root), "params": {"fresh": True}}, {"cancel": "c"}]
        for j in jobs:
            w.stdin.write(json.dumps(j) + "\n")
        w.stdin.flush()
        end = {}
        while len(end) < 4:
            e = json.loads(w.stdout.readline())
            if e["type"] in ("result", "error", "cancelled"):
                end[e["id"]] = e
        assert end["a"]["type"] == "result"
        if program == "python":  # the second variant continues the run that the first one cancelled
            assert end["a"]["result"]["tracks"]["cached"]
        assert end["b"]["type"] == "error" and end["b"]["code"] == "project_missing"
        assert end["d"]["type"] == "result", "loading the solver must not deadlock"
        assert end["c"]["type"] == "cancelled"
        w.stdin.write('{"quit": true}\n')
        w.stdin.flush()
        assert w.wait(10) == 0
    finally:
        w.kill()


def test_vfr_export_is_conformed(tmp_path):
    from studio.media.ffmpeg import tool
    src, _ = clip("walk", 60)
    v = tmp_path / "vfr.mkv"
    subprocess.run([tool("ffmpeg"), "-v", "error", "-i", str(src), "-vf", "setpts='(N+if(gt(N,30),(N-30)*0.5,0))/30/TB'", "-fps_mode", "passthrough", "-crf", "12", str(v)], check=True)
    p = Project.create(tmp_path, "v")
    do(p, "import_media", {"path": str(v)})
    assert p.media["vfr"]
    do(p, "solve")
    do(p, "export")
    man, root = exchange.load(str(p.path("exports", "blender")))
    assert not man["plate"].get("external") and man["timing"]["variable_source_rate"]
    with np.load(Path(root) / "data/frame_map.npz") as z:
        assert len(z["seconds"]) == 60 and z["seconds"][-1] > 2.4
    assert load_media(p)[0]["frame_count"] == 60
