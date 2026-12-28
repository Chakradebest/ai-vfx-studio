"""Camera solving: from feature tracks to a camera path, a lens and a sparse point cloud."""

from __future__ import annotations

import shutil
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from studio.calibration.resection import frame_stats, refine_points, refine_poses, reprojection
from studio.calibration.rotation import solve_rotation
from studio.core.camera import Intrinsics, focal_mm_to_px
from studio.core.errors import StudioError
from studio.core.transforms import interpolate_poses, rotation_angle_deg, umeyama
from studio.jobs.context import JobContext
from studio.storage.files import write_json
from studio.tracking.keyframes import select_keyframes
from studio.tracking.store import TrackStore

KEYFRAME, SOLVED, INTERPOLATED, UNSOLVED = 0, 1, 2, 3
STATUS_NAMES = {KEYFRAME: "keyframe", SOLVED: "solved", INTERPOLATED: "interpolated", UNSOLVED: "unsolved"}


@dataclass
class SolveSettings:
    focal_mode: str = "auto"  # auto: estimate, approx: start from the given value and refine, fixed, zoom: changes over time
    focal_px: float | None = None
    focal_hint: float | None = None  # read from the picture; a starting point and the answer when the footage cannot tell
    distortion: str = "auto"  # auto, none, radial, full
    known_distortion: tuple | None = None  # (k1, k2, p1, p2) from a calibration profile, kept fixed
    refine_principal_point: bool = False
    motion: str = "auto"  # auto, free, tripod
    max_keyframes: int = 400
    keyframe_density: float = 1.0
    refine_fast_gaps: bool = True
    rolling_shutter: str = "auto"  # auto: correct it and fit each frame to the picture, path: keep the true camera path, off
    readout: float | None = None  # known readout time as a fraction of the frame interval
    seed: int = 1


def camera_settings(cam: dict, width: int, media: dict) -> dict:
    """Translate the project's camera panel (or metadata) into solver settings."""
    sensor = float(cam.get("sensor_width_mm") or 36.0)
    mode = cam.get("mode", "auto")
    out = {"focal_mode": mode, "distortion": cam.get("distortion", "auto"),
           "refine_principal_point": bool(cam.get("refine_principal_point")),
           "rolling_shutter": cam.get("rolling_shutter", "auto")}
    if cam.get("focal_mm") and mode in ("fixed", "approx", "zoom"):
        out["focal_px"] = focal_mm_to_px(float(cam["focal_mm"]), sensor, width)
    elif mode == "auto" and media.get("focal_35mm"):
        out["focal_mode"], out["focal_px"] = "approx", focal_mm_to_px(media["focal_35mm"], 36.0, width)
    elif mode == "auto" and media.get("detected", {}).get("lens"):
        out["focal_hint"] = media["detected"]["lens"]["focal_px"]
    elif mode in ("fixed", "approx"):
        raise StudioError("focal_needed", "Enter the focal length, or choose automatic estimation.")
    if cam.get("known_distortion"):
        out["known_distortion"] = tuple(cam["known_distortion"])
    return out


# ---------------------------------------------------------------- analysis
def classify_motion(obs, width: int) -> dict:
    """Compare a homography with a fundamental matrix on keyframe pairs that moved enough.

    When one homography explains almost everything, the camera only turned or the scene is flat.
    """
    thr = max(1.0, width / 1280 * 1.2)
    ratios, moves = [], []
    n = len(obs)
    for d in sorted({max(1, n // 12), max(1, n // 6), max(1, n // 3)}):
        for i in range(0, n - d, max(1, (n - d) // 8)):
            _, a, b = np.intersect1d(obs[i][0], obs[i + d][0], assume_unique=True, return_indices=True)
            if len(a) < 40:
                continue
            p, q = obs[i][1][a].astype(np.float64), obs[i + d][1][b].astype(np.float64)
            mv = float(np.median(np.linalg.norm(p - q, axis=1)))
            moves.append(mv)
            if mv < 0.01 * width:
                continue
            _, mh = cv2.findHomography(p, q, cv2.RANSAC, thr, maxIters=2000)
            _, mf = cv2.findFundamentalMat(p, q, cv2.FM_RANSAC, thr, 0.999)
            if mh is not None and mf is not None and mf.sum() > 20:
                ratios.append(float(mh.sum() / mf.sum()))
    return {"homography_ratio": float(np.median(ratios)) if ratios else None, "pairs": len(ratios),
            "max_move_px": max(moves, default=0.0)}


def _choose_segment(st: TrackStore, ctx: JobContext) -> tuple[int, int]:
    segs = st.segments()
    a, b = max(segs, key=lambda s: s[1] - s[0])
    if len(segs) > 1:
        cuts = ", ".join(str(int(c)) for c in st.cuts[:6])
        ctx.warn("scene_cuts", f"The range contains {len(st.cuts)} cut(s), at frame {cuts}. "
                 f"Only the longest shot was solved: frames {st.frames[a]}–{st.frames[b]}.",
                 "Set the range to another shot to solve it separately.")
    return a, b


# ---------------------------------------------------------------- structure from motion
def _write_database(path: Path, obs, cam0, per_image: bool):
    import pycolmap as pc
    db = pc.Database.open(str(path))
    cams = []
    try:
        for i, (_, xy) in enumerate(obs):
            if per_image or i == 0:
                cam = pc.Camera(model=cam0["model"], width=cam0["width"], height=cam0["height"], params=cam0["params"])
                cam.has_prior_focal_length = cam0["prior"]
                cam.camera_id = db.write_camera(cam)
                rig = pc.Rig(rig_id=cam.camera_id)
                rig.add_ref_sensor(cam.sensor_id)
                db.write_rig(rig, use_rig_id=True)
                cams.append(cam)
            cam = cams[-1]
            im = pc.Image(name=f"{i:06d}", camera_id=cam.camera_id, image_id=i + 1)
            db.write_image(im, use_image_id=True)
            fr = pc.Frame(frame_id=i + 1, rig_id=cam.camera_id)
            fr.add_data_id(im.data_id)
            db.write_frame(fr, use_frame_id=True)
            db.write_keypoints(i + 1, xy.astype(np.float32))
        pairs = []
        n = len(obs)
        for i in range(n):
            gaps = list(range(1, 9)) + [12, 16, 24, 32, 48, 64, 96, 128]
            for d in gaps:
                if i + d >= n:
                    break
                _, a, b = np.intersect1d(obs[i][0], obs[i + d][0], assume_unique=True, return_indices=True)
                if len(a) < 20:
                    if d > 2:
                        break
                    continue
                db.write_matches(i + 1, i + d + 1, np.stack([a, b], 1).astype(np.uint32))
                pairs.append(f"{i:06d} {i + d:06d}")
    finally:
        db.close()
    return pairs


def _camera_params(width, height, f, distortion: str, known, pp):
    cx, cy = pp or (width / 2, height / 2)
    if known:
        return "OPENCV", [f, f, cx, cy, *known]
    if distortion == "none":
        return "SIMPLE_PINHOLE", [f, cx, cy]
    if distortion == "full":
        return "RADIAL", [f, cx, cy, 0.0, 0.0]
    return "SIMPLE_RADIAL", [f, cx, cy, 0.0]


def intrinsics_from_colmap(cam) -> Intrinsics:
    p, m = list(cam.params), cam.model.name
    w, h = cam.width, cam.height
    if m == "SIMPLE_PINHOLE":
        return Intrinsics(w, h, p[0], p[0], p[1], p[2])
    if m == "SIMPLE_RADIAL":
        return Intrinsics(w, h, p[0], p[0], p[1], p[2], p[3])
    if m == "RADIAL":
        return Intrinsics(w, h, p[0], p[0], p[1], p[2], p[3], p[4])
    if m == "OPENCV":
        return Intrinsics(w, h, *p)
    raise ValueError(m)


def _run_sfm(work: Path, obs, width, height, f, s: SolveSettings, ctx: JobContext, prior: bool, threads: int = -1):
    import pycolmap as pc
    pc.logging.minloglevel = 2
    pc.logging.stderrthreshold = 2
    pc.set_random_seed(s.seed)
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    model, params = _camera_params(width, height, f, s.distortion, s.known_distortion, None)
    zoom = s.focal_mode == "zoom"
    if zoom:
        model, params = "SIMPLE_PINHOLE", params[:1] + [width / 2, height / 2]
    db = work / "database.db"
    pairs = _write_database(db, obs, {"model": model, "params": params, "width": width, "height": height, "prior": prior}, zoom)
    if len(pairs) < 2:
        raise StudioError("few_tracks", "Too few points could be followed between frames.",
                          "Try the High quality preset, turn on Enhance contrast, or exclude moving objects.")
    pf = work / "pairs.txt"
    pf.write_text("\n".join(pairs))
    px = max(1.0, width / 1920 * 1.5)
    tv = pc.TwoViewGeometryOptions()
    tv.min_num_inliers = 15
    tv.ransac.max_error = 2 * px
    tv.ransac.random_seed = s.seed
    token = pc.CancellationToken()
    pc.verify_matches(str(db), str(pf), tv, cancellation_token=token)
    ctx.check()

    fixed = s.focal_mode == "fixed"
    o = pc.IncrementalPipelineOptions()
    o.random_seed = s.seed
    o.extract_colors = False
    o.min_model_size = 3
    o.max_num_models = 3
    o.ba_refine_focal_length = not fixed
    o.ba_refine_extra_params = s.known_distortion is None and s.distortion != "none" and not zoom
    o.mapper.abs_pose_refine_focal_length = not fixed
    o.mapper.abs_pose_refine_extra_params = False
    o.mapper.init_max_error = 2 * px
    o.mapper.abs_pose_max_error = 5 * px
    o.mapper.filter_max_reproj_error = 2 * px
    o.mapper.filter_min_tri_angle = 0.8
    o.mapper.init_min_tri_angle = 8.0
    o.mapper.init_min_num_inliers = 50
    o.mapper.init_max_forward_motion = 1.0  # dolly shots move along the view axis
    o.num_threads = threads
    o.triangulation.min_angle = 0.8
    o.max_extra_param = 1.0
    n = len(obs)
    if n > 40:
        # Video keyframes form a chain, so local refinement keeps them accurate while the model grows, and the final
        # adjustment does the rest. Measured on 80 keyframes: 7 s instead of 30 s for the same lens and error.
        o.ba_global_frames_ratio = o.ba_global_points_ratio = 1.4
        o.ba_global_max_num_iterations = 20
        o.ba_global_max_refinements = 1
        o.ba_local_max_refinements = 1
        o.ba_local_max_num_iterations = 12
        o.num_threads = 4 if threads < 0 else min(threads, 4)
    done = [0]

    def on_image():
        done[0] += 1
        ctx.progress(min(1.0, done[0] / n), f"Keyframe {min(done[0], n)} of {n}")
        if ctx.cancelled:
            token.cancel()

    recs = pc.incremental_mapping(str(db), str(work), str(work), o, next_image_callback=on_image, cancellation_token=token)
    ctx.check()
    if not recs:
        return None
    return max(recs.values(), key=lambda r: (r.num_reg_images(), r.num_points3D()))


def _score(rec, n: int, width: int) -> float:
    """Higher is better: keyframes explained first, then observations explained, then error."""
    if rec is None:
        return -1.0
    return (rec.num_reg_images() / n + 0.2 * min(1.0, rec.compute_mean_observations_per_reg_image() / 400)
            - 0.5 * rec.compute_mean_reprojection_error() * 1920 / width / 2)


def _plausible(rec, width: int) -> bool:
    """Real lenses on real cameras: 16 to 90 mm full-frame equivalent and moderate distortion."""
    for c in rec.cameras.values():
        k = intrinsics_from_colmap(c)
        if not 0.44 < k.fx / width < 2.5 or abs(k.k1) > 0.45:
            return False
    return True


def _observation_table(rec, ids):
    where = {i: j for j, i in enumerate(ids)}
    pid, img, uv = [], [], []
    for p, point in rec.points3D.items():
        for e in point.track.elements:
            j = where.get(e.image_id)
            if j is not None:
                pid.append(p), img.append(j), uv.append(rec.images[e.image_id].points2D[e.point2D_idx].xy)
    points, inv = np.unique(np.array(pid), return_inverse=True)
    return ids, points, inv, np.array(img), np.array(uv)


def _robust_cost(rec, table, scale: float) -> float:
    ids, points, inv, img, uv = table
    xyz = np.array([rec.points3D[int(p)].xyz for p in points])
    pose = [rec.images[i].cam_from_world() for i in ids]
    r = np.array([p.rotation.matrix() for p in pose])
    t = np.array([p.translation for p in pose])
    k = intrinsics_from_colmap(rec.cameras[rec.images[ids[0]].camera_id])
    e = reprojection(k, r, t, img, xyz[inv], uv)
    return float(np.log1p((np.where(np.isfinite(e), e, 1e3) / scale) ** 2).sum())


def _focal_profile(rec, width: int, ctx: JobContext):
    """Refit the scene at a ladder of fixed focal lengths and compare robust cost on the same observations.

    Returns (best focal, relative uncertainty, low, high): low..high are the focal lengths whose cost is within
    2 percent of the best, which is about what tracking noise alone can change.
    """
    import pycolmap as pc
    grid = width * np.geomspace(0.45, 2.5, 13)
    f_now = rec.cameras[next(iter(rec.cameras))].mean_focal_length()
    ids = sorted(rec.reg_image_ids())
    ids = [ids[i] for i in np.unique(np.linspace(0, len(ids) - 1, 40).astype(int))]
    cost = np.full(len(grid), np.nan)
    table = _observation_table(rec, ids)
    start = int(np.argmin(np.abs(np.log(grid / f_now))))
    for direction in (range(start, len(grid)), range(start - 1, -1, -1)):
        cur = pc.Reconstruction(rec)
        for g in direction:
            ctx.check()
            for c in cur.cameras.values():
                p = np.array(c.params)
                p[0] = grid[g]
                c.params = p
            o = pc.BundleAdjustmentOptions()
            o.refine_focal_length = o.refine_extra_params = o.refine_principal_point = False
            o.print_summary = False
            o.ceres.loss_function_type = pc.LossFunctionType.CAUCHY
            o.ceres.loss_function_scale = max(0.5, width / 1920)
            o.ceres.solver_options.max_num_iterations = 25
            cfg = pc.BundleAdjustmentConfig()
            for i in ids:
                cfg.add_image(i)
            cfg.fix_gauge(pc.BundleAdjustmentGauge.TWO_CAMS_FROM_WORLD)
            pc.create_default_bundle_adjuster(o, cfg, cur).solve()
            cost[g] = _robust_cost(cur, table, o.ceres.loss_function_scale)
            ctx.progress(np.isfinite(cost).mean(), f"Testing {grid[g]:.0f} px")
    j = int(np.nanargmin(cost))
    x = np.log(grid)
    best = x[j]
    if 0 < j < len(grid) - 1:  # parabola through the three lowest samples
        c0, c1, c2 = cost[j - 1:j + 2]
        den = c0 - 2 * c1 + c2
        if den > 0:
            best += 0.5 * (c0 - c2) / den * (x[1] - x[0])
    lim = 1.02 * cost[j]
    fine = np.linspace(x[0], x[-1], 400)
    ok = fine[np.interp(fine, x, cost) <= lim]
    lo, hi = float(np.exp(min(ok.min(), best))), float(np.exp(max(ok.max(), best)))
    if j in (0, len(grid) - 1):
        return float("nan"), 1.0, lo, hi  # still improving at an unrealistic lens: the model is wrong, not the lens
    return float(np.exp(best)), float((np.log(hi) - np.log(lo)) / 2), lo, hi


def _final_ba(rec, s: SolveSettings, width: int, covariance: bool = True, center: bool = False, iterations: int = 60):
    """Robust joint refinement, then focal length uncertainty from the normal equations."""
    import pycolmap as pc
    o = pc.BundleAdjustmentOptions()
    o.refine_focal_length = s.focal_mode != "fixed"
    o.refine_extra_params = s.known_distortion is None and s.distortion != "none" and s.focal_mode != "zoom"
    o.refine_principal_point = s.refine_principal_point and s.focal_mode != "zoom"
    o.print_summary = False
    o.ceres.loss_function_type = pc.LossFunctionType.CAUCHY
    o.ceres.loss_function_scale = max(0.5, width / 1920)
    o.ceres.solver_options.max_num_iterations = iterations
    pc.bundle_adjustment(rec, o)
    if not covariance:
        return None
    if not o.refine_focal_length and not center:
        return 0.0
    try:
        cfg = pc.BundleAdjustmentConfig()
        ids = sorted(rec.reg_image_ids())
        for i in ids:
            cfg.add_image(i)
        cfg.fix_gauge(pc.BundleAdjustmentGauge.TWO_CAMS_FROM_WORLD)
        adj = pc.create_default_ceres_bundle_adjuster(o, cfg, rec)
        co = pc.BACovarianceOptions()
        co.params = pc.BACovarianceOptionsParams.ALL
        cov = pc.estimate_ba_covariance(co, rec, adj)
        if cov is None:
            return (None, None) if center else None
        cid = next(iter(rec.cameras))
        c = cov.get_other_params_cov(rec.cameras[cid].params)
        # Errors along one feature track are correlated, so there is less independent evidence than observations.
        err = max(rec.compute_mean_reprojection_error(), 0.1) * np.sqrt(max(1.0, rec.compute_mean_track_length()))
        unc = float(np.sqrt(c[0, 0]) * err / rec.cameras[cid].mean_focal_length()) if o.refine_focal_length else 0.0
        if center:
            at = 1 if o.refine_focal_length else 0
            return unc, c[at:at + 2, at:at + 2] * err**2
        return unc
    except Exception:  # uncertainty is extra information; its absence is reported as unknown
        return (None, None) if center else None


def pc_copy(rec):
    import pycolmap as pc
    return pc.Reconstruction(rec)


def _move_observations(rec, obs, offset: int = 0) -> None:
    for i in rec.reg_image_ids():
        xy = obs[i - 1 + offset][1]
        for j, p in enumerate(rec.images[i].points2D):
            p.xy = xy[j]


class _Rows:
    """Keyframe observations with the rolling shutter taken out."""

    def __init__(self, obs_at, st, info: dict, keys):
        from studio.calibration.rolling import RowTiming
        self.timing, self.keys = RowTiming(obs_at, st.frames, info), keys
        self.speed = np.asarray(st.flow)[keys]

    def obs(self) -> list[tuple[np.ndarray, np.ndarray]]:
        raw = [self.timing.at(i) for i in self.keys]
        cnt = np.bincount(np.concatenate([r[0] for r in raw]).astype(np.int64)) if raw else np.zeros(0)
        return [(ids[cnt[ids] >= 2], xy[cnt[ids] >= 2]) for ids, xy in raw]

    def measure(self, rec, s: SolveSettings, width: int, ctx: JobContext, offset: int = 0):
        """Estimate the readout time from a finished reconstruction. Returns corrected observations, or None without a clear effect."""
        images = sorted(rec.reg_image_ids())
        if len(images) > 40:
            images = [images[i] for i in np.unique(np.linspace(0, len(images) - 1, 40).astype(int))]
        free = replace(s, distortion="auto" if s.distortion == "none" else s.distortion)
        scale = max(0.5, width / 1920)

        def cost(readout: float) -> float:
            ctx.check()
            self.timing.readout = readout
            obs = self.obs()
            q = pc_copy(rec)
            _move_observations(q, obs, offset)
            _final_ba(q, free, width, covariance=False, iterations=15)
            return _robust_cost(q, _observation_table(q, images), scale)

        with ctx.stage("Measuring rolling shutter"):
            best, gain = self.timing.estimate(cost)
        # A global shutter gives a minimum at zero. Smaller gains than this can come from noise.
        self.timing.readout = best if gain > 0.015 and abs(best) > 0.05 else 0.0
        ctx.log(f"Rolling shutter: readout {best:.2f} of a frame, error {100 * gain:.1f}% lower")
        return self.obs() if self.timing.readout else None


def _refine_lens(rec, s: SolveSettings, width: int, unc):
    """Free the lens center and a second distortion term when the footage determines them.

    On weak footage these absorb noise, so they are kept only when the center moves by more than its uncertainty allows
    and the result is a believable lens.
    """
    import pycolmap as pc
    if s.focal_mode == "zoom" or s.distortion != "auto" or s.known_distortion is not None or s.refine_principal_point \
            or unc is None or unc > 0.015:
        return unc
    q = pc_copy(rec)
    for i, c in list(q.cameras.items()):
        if c.model.name != "SIMPLE_RADIAL":
            return unc
        q.cameras[i] = pc.Camera(model="RADIAL", width=c.width, height=c.height, params=[*c.params, 0.0], camera_id=i)
    new, cov = _final_ba(q, replace(s, refine_principal_point=True), width, center=True)
    if new is None or new > 0.02 or cov is None or not _plausible(q, width):
        return unc
    c = next(iter(q.cameras.values()))
    d = np.array([c.params[1] - c.width / 2, c.params[2] - c.height / 2])
    sure = bool(d @ np.linalg.solve(cov, d) > 16)  # four standard deviations
    if not sure or np.abs(d).max() > 0.06 * width or np.sqrt(np.linalg.eigvalsh(cov)[-1]) > 0.006 * width or abs(c.params[4]) > 0.8:
        return unc
    for i in list(rec.cameras):
        rec.cameras[i] = q.cameras[i]
    for i in rec.reg_image_ids():
        f = rec.images[i].frame_id
        rec.frames[f].rig_from_world = q.frames[f].rig_from_world
    for p in rec.point3D_ids():
        rec.points3D[p].xyz = q.points3D[p].xyz
    rec.update_point_3d_errors()
    return new


def _apply_profile(rec, s: SolveSettings, width: int, profile, ctx: JobContext) -> float:
    """Use the measured focal length if the footage pins it down, otherwise a normal lens within the supported range."""
    f, unc, lo, hi = profile
    wide_open = unc > 0.12
    prior = s.focal_px or s.focal_hint or 0.96 * width  # about 35 mm full frame
    if np.isnan(f):
        f = prior
        ctx.warn("unreliable_solve", "The tracked points do not agree on one realistic lens, so this solve is unreliable.",
                 "A large moving object usually causes this. Exclude it with a mask, or enter the focal length, and solve again.")
    elif wide_open:
        f = float(np.clip(prior, lo, hi))
        mm = 36 / width
        ctx.warn("focal_ambiguous", f"This camera move fits any focal length from about {lo * mm:.0f} to {hi * mm:.0f} mm "
                 f"(full-frame equivalent). {f * mm:.0f} mm was used.",
                 "Moving straight ahead or without turning hides the focal length. Enter it if you know it.")
    for c in rec.cameras.values():
        p = np.array(c.params)
        p[0] = f
        if c.model.name == "OPENCV":
            p[1] = f
        c.params = p
    _final_ba(rec, replace(s, focal_mode="fixed", distortion="none"), width)
    if not wide_open and s.known_distortion is None:
        _final_ba(rec, replace(s, distortion="none"), width)
    return unc


def _unpack(rec, obs):
    """Arrays of a COLMAP reconstruction: keyframe indices, poses, lens, and points keyed by track id."""
    reg = sorted(rec.reg_image_ids())
    kf = np.array([i - 1 for i in reg])
    k_all = {i: intrinsics_from_colmap(rec.cameras[rec.images[i].camera_id]) for i in reg}
    k = k_all[reg[len(reg) // 2]]
    kr = np.array([rec.images[i].cam_from_world().rotation.matrix() for i in reg])
    kt = np.array([rec.images[i].cam_from_world().translation for i in reg])
    kfocal = np.array([k_all[i].fx for i in reg])
    point_ids, xyz, err, tlen, tri = [], [], [], [], []
    centers = {i: -kr[j].T @ kt[j] for j, i in enumerate(reg)}
    for p in rec.points3D.values():
        els = p.track.elements
        ids = np.array([obs[e.image_id - 1][0][e.point2D_idx] for e in els])
        point_ids.append(int(np.bincount(ids - ids.min()).argmax() + ids.min()))
        xyz.append(p.xyz), err.append(p.error), tlen.append(len(els))
        rays = np.array([p.xyz - centers[e.image_id] for e in (els[0], els[-1])])
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        tri.append(np.degrees(np.arccos(np.clip(rays[0] @ rays[1], -1, 1))))
    point_ids, xyz = np.array(point_ids), np.array(xyz)
    err, tlen, tri = np.array(err), np.array(tlen), np.array(tri)
    # One track may have been split into several points; keep the longest.
    order = np.lexsort((-tlen, point_ids))
    keep = order[np.concatenate([[True], np.diff(point_ids[order]) > 0])]
    return kf, kr, kt, k, kfocal, point_ids[keep], xyz[keep], err[keep], tlen[keep], tri[keep]


WINDOW, OVERLAP = 80, 24


def _solve_windows(work: Path, obs, w: int, h: int, f_guess: float, s: SolveSettings, ctx: JobContext, rows=None):
    """Long shots: solve overlapping windows of keyframes, join them through shared tracks, refine together.

    COLMAP's cost grows much faster than the number of keyframes, so this keeps the time proportional to length.
    Returns (parts, focal uncertainty), or None when no window pins down the lens and the whole shot must decide.
    """
    if rows and s.rolling_shutter != "off" and s.readout is None:
        # Measure the shutter once, on the part of the shot that moves most.
        speed = np.convolve(rows.speed, np.ones(WINDOW), "valid")
        at = int(np.argmax(speed))
        rec = _run_sfm(work.with_name(f"{work.name}_r"), obs[at:at + WINDOW], w, h, f_guess, s, ctx, bool(s.focal_px))
        if rec is not None and rec.num_points3D() >= 30:
            _final_ba(rec, s, w)
            if new := rows.measure(rec, s, w, ctx, at):
                obs = new
    n = len(obs)
    count = max(2, int(np.ceil((n - OVERLAP) / (WINDOW - OVERLAP))))
    starts = np.linspace(0, n - WINDOW, count).round().astype(int)
    lens = None
    solved: dict[int, tuple] = {}
    for i in (0, count // 2, count - 1):
        rec = _run_sfm(work.with_name(f"{work.name}_c{i}"), obs[starts[i]:starts[i] + WINDOW], w, h, f_guess, s, ctx, bool(s.focal_px))
        if rec is None or rec.num_points3D() < 30 or rec.num_reg_images() < 0.8 * WINDOW:
            continue
        unc = _final_ba(rec, s, w)
        unc = _refine_lens(rec, s, w, unc)
        if s.focal_mode == "fixed" or (unc is not None and unc < 0.02 and _plausible(rec, w)):
            solved[i] = _unpack(rec, obs[starts[i]:starts[i] + WINDOW])
            lens = solved[i][3], unc
            break
    if lens is None:
        return None
    k, unc = lens
    fixed = replace(s, focal_mode="fixed", known_distortion=(k.k1, k.k2, k.p1, k.p2))
    done = [len(solved)]

    def one(i: int):
        o = obs[starts[i]:starts[i] + WINDOW]
        rec = _run_sfm(work.with_name(f"{work.name}_{i}"), o, w, h, k.fx, fixed, JobContext(cancel=ctx.cancel_event), True, 8)
        done[0] += 1
        ctx.progress(done[0] / count, f"Part {done[0]} of {count}", force=True)
        return i, None if rec is None or rec.num_points3D() < 30 else _unpack(rec, o)

    with ThreadPoolExecutor(3) as ex:
        solved.update({i: p for i, p in ex.map(one, [i for i in range(count) if i not in solved]) if p})
    # Join outward from the longest run of solved windows.
    runs = _runs(np.array([i in solved for i in range(count)]))
    first, last = max(runs, key=lambda r: r[1] - r[0])
    kf, kr, kt, _, _, pid, xyz, err, tlen, tri = solved[first]
    kf = kf + starts[first]
    for i in range(first + 1, last + 1):
        f2, r2, t2, _, _, p2, x2, e2, l2, a2 = solved[i]
        _, u, v = np.intersect1d(pid, p2, assume_unique=True, return_indices=True)
        fit = _robust_similarity(x2[v], xyz[u]) if len(u) >= 20 else None
        if fit is None:
            break
        sc, rot, tr = fit
        c2 = -np.einsum("nji,nj->ni", r2, t2)
        r2 = r2 @ rot.T
        t2 = -np.einsum("nij,nj->ni", r2, sc * c2 @ rot.T + tr)
        new = f2 + starts[i] > kf[-1]
        kf, kr, kt = np.concatenate([kf, (f2 + starts[i])[new]]), np.concatenate([kr, r2[new]]), np.concatenate([kt, t2[new]])
        add = ~np.isin(p2, pid)
        pid = np.concatenate([pid, p2[add]])
        xyz = np.concatenate([xyz, sc * x2[add] @ rot.T + tr])
        err, tlen, tri = np.concatenate([err, e2[add]]), np.concatenate([tlen, l2[add]]), np.concatenate([tri, a2[add]])
        o = np.argsort(pid)
        pid, xyz, err, tlen, tri = pid[o], xyz[o], err[o], tlen[o], tri[o]
    # Alternate between points and cameras over the whole shot, so the seams share the remaining error.
    idx, pi, uv = _collect(kf, lambda j: obs[j], pid, 10**6)
    scale = max(0.7, w / 1920)
    c = -np.einsum("nji,nj->ni", kr, kt)
    size = max(float(np.linalg.norm(np.ptp(c, axis=0))), 1e-9)
    for i in range(24):
        ctx.check()
        ctx.progress((i + 1) / 24, "Joining the parts")
        xyz = refine_points(k, kr, kt, idx, pi, xyz, uv, scale)
        kr, kt, _ = refine_poses(k, kr, kt, idx, xyz[pi], uv, 4, scale)
        c, before = -np.einsum("nji,nj->ni", kr, kt), c
        if np.linalg.norm(c - before, axis=1).max() < 3e-5 * size:
            break
    return (kf, kr, kt, k, np.full(len(kf), k.fx), pid, xyz, err, tlen, tri), unc, obs


def _robust_similarity(a: np.ndarray, b: np.ndarray):
    """Similarity from a to b that ignores badly triangulated points."""
    use = np.ones(len(a), bool)
    for _ in range(8):
        sc, rot, tr = umeyama(a[use], b[use])
        e = np.linalg.norm(sc * a @ rot.T + tr - b, axis=1)
        new = e <= max(2.5 * np.median(e[use]), 1e-9)
        if new.sum() < 12:
            return None
        if (new == use).all():
            break
        use = new
    return sc, rot, tr


# ---------------------------------------------------------------- whole solve
def solve(st: TrackStore, info: dict, pts: np.ndarray, first: int, last: int, s: SolveSettings, out: Path,
          ctx: JobContext | None = None, disabled: set[int] | None = None,
          user_tracks: list[tuple[int, np.ndarray, np.ndarray]] | None = None, label: str = "") -> dict:
    """Solve the camera and write the result folder ``out``. Returns its metadata."""
    ctx = ctx or JobContext()
    out = Path(out)
    w, h = info["width"], info["height"]
    px = w / 1920  # error thresholds scale with resolution
    t_begin = time.perf_counter()
    bad = np.array(sorted(disabled or ()), dtype=np.int64)
    extra: dict[int, list] = {}
    for tid, fr, xy in user_tracks or []:
        for f, p in zip(fr, xy):
            extra.setdefault(int(f), []).append((tid, p))

    def obs_at(i: int):
        ids, xy = st.at(i)
        if len(bad):
            m = ~np.isin(ids, bad)
            ids, xy = ids[m], xy[m]
        more = extra.get(int(st.frames[i]))
        if more:
            ids = np.concatenate([ids, np.array([m[0] for m in more], ids.dtype)])
            xy = np.concatenate([xy, np.array([m[1] for m in more], xy.dtype)])
        return ids, xy

    with ctx.stage("Choosing keyframes"):
        a, b = _choose_segment(st, ctx)
        if b - a < 4:
            raise StudioError("range_short", "The shot is too short to solve.", "Use at least 10 frames with camera movement.")
        path = float(st.flow[a + 1:b + 1].sum())
        keys = select_keyframes(st, a, b, w, s.max_keyframes, s.keyframe_density)
        rows = _Rows(obs_at, st, info, keys)
        if s.readout is not None:
            rows.timing.readout = float(s.readout)
        obs = rows.obs()
        if np.median([len(o[0]) for o in obs]) < 25:
            raise StudioError("few_tracks", "Too few features could be tracked to solve this shot.",
                              "Footage with little texture, strong blur or large excluded areas causes this. Try the High "
                              "quality preset or Enhance contrast, or reduce the excluded areas.")
        motion = classify_motion(obs, w)

    ratio = motion["homography_ratio"]
    static = path < 0.004 * w or motion["max_move_px"] < 0.0025 * w
    tripod_like = static or (ratio is not None and ratio > 0.93)
    f_guess = s.focal_px or s.focal_hint or 1.2 * max(w, h) * 0.8
    fixed = s.focal_mode == "fixed"
    if s.motion == "tripod" or (s.motion == "auto" and tripod_like and s.focal_mode != "zoom"):
        with ctx.stage("Solving rotation"):
            rot = solve_rotation(obs, w, h, f_guess, fixed or static)

        def as_tripod():
            return _finish_rotation(st, info, pts, first, last, s, out, ctx, a, b, keys, obs, obs_at, rot, motion,
                                    static, t_begin, label)

        # A real tripod shot fits a pure rotation down to tracking noise. A travelling camera in front of a flat
        # surface also satisfies a homography, but not this.
        if rot and (static or s.motion == "tripod" or rot[2] < 0.5 * max(1, px)):
            return as_tripod()
    else:
        rot = None
    work = out.parent / f".work_{uuid.uuid4().hex[:8]}"
    try:
        profile = None
        with ctx.stage("Reconstructing the scene"):
            rec = parts = f_unc = None
            trusted = False
            if len(keys) > 1.5 * WINDOW and s.focal_mode != "zoom":
                res = _solve_windows(work, obs, w, h, f_guess, s, ctx, rows)
                if res:
                    parts, f_unc, obs = res
                    trusted = True
            if not parts:
                rec = _run_sfm(work, obs, w, h, f_guess, s, ctx, bool(s.focal_px))
                if s.rolling_shutter != "off" and s.readout is None and s.focal_mode != "zoom" and rec is not None \
                        and rec.num_points3D() >= 30 and rec.num_reg_images() >= 0.8 * len(keys):
                    _final_ba(rec, s, w, covariance=False)
                    if _plausible(rec, w) and (new := rows.measure(rec, s, w, ctx)):
                        obs = new
                        _move_observations(rec, obs)
                        _final_ba(rec, s, w, covariance=False)
                        # Solving again from the better guess often recovers cameras that the shutter had bent. Keep it if it fits.
                        again = _run_sfm(work, obs, w, h, rec.cameras[next(iter(rec.cameras))].mean_focal_length(), s, ctx, True)
                        if again is not None and again.num_reg_images() >= rec.num_reg_images():
                            _final_ba(again, s, w, covariance=False)
                            if _plausible(again, w) and again.compute_num_observations() >= 0.95 * rec.compute_num_observations() \
                                    and again.compute_mean_reprojection_error() <= 1.1 * rec.compute_mean_reprojection_error():
                                rec = again
            if rec is not None and rec.num_points3D() >= 30 and rec.num_reg_images() >= 0.8 * len(keys):
                if s.focal_mode in ("fixed", "zoom"):
                    trusted = True
                elif _plausible(rec, w):
                    f_unc = _final_ba(rec, s, w)
                    ctx.log(f"Free solve: focal {rec.cameras[1].mean_focal_length():.0f} px, uncertainty {f_unc}")
                    trusted = f_unc is not None and f_unc < 0.02 and _plausible(rec, w)
            if not trusted and s.focal_mode in ("auto", "approx"):
                # The free solve is missing, implausible or weakly constrained. Fix the focal length instead,
                # and measure which values the footage actually supports.
                sf = replace(s, focal_mode="fixed", distortion="none") if not s.known_distortion else replace(s, focal_mode="fixed")
                fs = [f_guess * m for m in ((0.85, 1.0, 1.2) if s.focal_px else (0.62, 1.0, 1.6))]
                with ThreadPoolExecutor(3) as ex:
                    recs = list(ex.map(lambda a: _run_sfm(work.with_name(f"{work.name}_{a[0]}"), obs, w, h, a[1], sf, ctx, True, 6),
                                       enumerate(fs)))
                scores = [_score(r, len(keys), w) for r in recs]
                rec = recs[int(np.argmax(scores))]
        if not trusted and s.focal_mode in ("auto", "approx") and rec is not None and rec.num_reg_images() >= 3 \
                and rec.num_points3D() >= 30:
            with ctx.stage("Measuring focal length"):
                profile = _focal_profile(rec, w, ctx)
        if not parts and (rec is None or rec.num_reg_images() < max(3, 0.2 * len(keys)) or rec.num_points3D() < 30):
            if rot and rot[2] < 2.0 * max(1, px):
                return as_tripod()
            if tripod_like:
                raise StudioError("low_parallax", "Insufficient parallax for reliable translation estimation.",
                                  "The camera mostly turned in place. Solve as a tripod shot, or film with sideways movement.")
            raise StudioError("solve_failed", "No consistent camera path was found.",
                              "Exclude moving people and objects, choose the High quality preset, or enter the focal length "
                              "if you know it.", {"motion": motion})
        with ctx.stage("Bundle adjustment"):
            if parts:
                pass  # the windows were adjusted one by one and then refined together
            elif profile:
                f_unc = _apply_profile(rec, s, w, profile, ctx)
            else:
                f_unc = _final_ba(rec, s, w)
                f_unc = _refine_lens(rec, s, w, f_unc)
    finally:
        for d in out.parent.glob(f"{work.name}*"):
            shutil.rmtree(d, ignore_errors=True)

    zoom = s.focal_mode == "zoom"
    kf, kr, kt, k, kfocal, point_ids, xyz, err, tlen, tri = parts if parts else _unpack(rec, obs)

    if len(kf) < 0.9 * len(keys):
        lo, hi = st.frames[keys[kf[0]]], st.frames[keys[kf[-1]]]
        ctx.warn("partial", f"The reconstruction covers frames {lo}–{hi}; {len(keys) - len(kf)} keyframes did not fit.",
                 "Look for blur or moving objects in the missing part, or solve it as a separate range.")

    # --- every tracked frame -------------------------------------------------
    with ctx.stage("Solving every frame"):
        ti = np.arange(a, b + 1)
        idx, pi, uv = _collect(ti, rows.timing.at, point_ids, limit=400)
        tf = st.frames[ti].astype(float)
        key_t = st.frames[keys[kf]].astype(float)
        kc = -np.einsum("nji,nj->ni", kr, kt)
        r0, c0 = interpolate_poses(key_t, kr, kc, tf)
        t0 = -np.einsum("nij,nj->ni", r0, c0)
        foc = np.interp(tf, key_t, kfocal) if zoom else np.full(len(ti), k.fx)
        is_key = np.isin(ti, keys[kf])
        r1, t1, foc = refine_poses(k, r0, t0, idx, xyz[pi], uv, scale=max(0.7, px), focal=foc, refine_focal=zoom,
                                   focal_prior=2e5 if zoom else 0)
        med, n_in, n_obs, e = frame_stats(k, r1, t1, idx, xyz[pi], uv, foc, 3 * max(1, px))
        weak = np.flatnonzero((n_in < 0.5 * n_obs) & (n_obs >= 12))
        if len(weak):
            _recover(k, weak, r1, t1, idx, xyz[pi], uv, foc, px)
            med, n_in, n_obs, e = frame_stats(k, r1, t1, idx, xyz[pi], uv, foc, 3 * max(1, px))
        good = (n_in >= 12) & (n_in >= 0.35 * np.maximum(n_obs, 1))
        if good.sum() < 4:
            raise StudioError("solve_failed", "The camera path could not be confirmed on the individual frames.",
                              "Exclude moving objects and solve again.")

        inl = e < 3 * max(1, px)
        fit_px = float(np.median(e[inl]))
        readout, seen_at = rows.timing.readout, rows.timing.at
        if readout and s.rolling_shutter != "path":
            # The footage still has the shutter's skew. The camera that covers it best in every single frame keeps 3D objects in place.
            seen_at = obs_at
            uv_rs, uv = uv, _collect(ti, obs_at, point_ids, limit=400)[2]
            # Outliers are known by now. A wide loss balances all rows; a narrow one would settle on a few of them.
            skew = float(np.percentile(np.linalg.norm(uv - uv_rs, axis=1), 90))
            r1, t1, foc = refine_poses(k, r1, t1, idx[inl], xyz[pi[inl]], uv[inl], scale=max(0.7, px) + 2 * skew, focal=foc)
            med, _, _, e = frame_stats(k, r1, t1, idx, xyz[pi], uv, foc, 6 * max(1, px))

    res = _all_frames(st, info, pts, first, last, ti, r1, t1, foc, good, is_key, med, n_in, k, ctx, s,
                      (point_ids, xyz, seen_at), px)
    # A track is an outlier when most of its observations disagree with the solved camera.
    seen = np.bincount(pi, minlength=len(xyz))
    okc = np.bincount(pi[inl], minlength=len(xyz))
    perr = np.bincount(pi[inl], e[inl], len(xyz)) / np.maximum(okc, 1)
    frac = okc / np.maximum(seen, 1)
    conf = np.clip(frac, 0, 1) * np.clip(tri / 4, 0.1, 1) * np.clip(1.5 - perr / (2 * max(1, px)), 0.1, 1)
    keep = (frac > 0.5) & (seen > 0)
    parallax = float(np.median(tri))
    if parallax < 1.5:
        ctx.warn("low_parallax", "Insufficient parallax for reliable translation estimation.",
                 "Depth is weakly constrained. Entering the real focal length helps.")
    return _write(out, info, st, s, ctx, res, k, kfocal if zoom else None, f_unc,
                  dict(ids=point_ids[keep], xyz=xyz[keep], err=perr[keep], length=tlen[keep], angle=tri[keep], conf=conf[keep]),
                  "zoom" if zoom else "free", motion, len(keys), len(kf), float(np.median(e[inl])),
                  float(np.sqrt(np.mean(e[inl] ** 2))), float(inl.mean()), parallax, t_begin, label, readout, fit_px)


def _collect(tidx, obs_at, point_ids, limit: int):
    """Observations of reconstructed points on the given tracked frames."""
    ii, pp, uu = [], [], []
    for j, i in enumerate(tidx):
        ids, xy = obs_at(int(i))
        pos = np.searchsorted(point_ids, ids)
        pos[pos >= len(point_ids)] = 0
        m = point_ids[pos] == ids
        pos, xy = pos[m], xy[m]
        if len(pos) > limit:
            sel = np.linspace(0, len(pos) - 1, limit).astype(int)
            pos, xy = pos[sel], xy[sel]
        ii.append(np.full(len(pos), j)), pp.append(pos), uu.append(xy)
    return np.concatenate(ii), np.concatenate(pp), np.concatenate(uu).astype(float)


def _recover(k: Intrinsics, frames, r, t, idx, xyz, uv, foc, px) -> None:
    """Re-localize frames whose refinement started too far away, using P3P with RANSAC."""
    import pycolmap as pc
    for j in frames:
        m = idx == j
        cam = pc.Camera(model="OPENCV", width=k.width, height=k.height,
                        params=[foc[j], foc[j] * k.fy / k.fx, k.cx, k.cy, *k.dist])
        o = pc.AbsolutePoseEstimationOptions()
        o.ransac.max_error = 4 * max(1, px)
        o.ransac.random_seed = 1
        res = pc.estimate_and_refine_absolute_pose(uv[m], xyz[m], cam, o)
        if res and res["num_inliers"] >= 12:
            p = res["cam_from_world"]
            r[j], t[j] = p.rotation.matrix(), p.translation


def _all_frames(st, info, pts, first, last, ti, r, t, foc, good, is_key, med, n_in, k, ctx, s, geo, px) -> dict:
    """Extend tracked-frame poses to every source frame, checking interpolation and re-solving where it is not good enough."""
    frames = np.arange(first, last + 1)
    c = -np.einsum("nji,nj->ni", r, t)
    tf = st.frames[ti]
    time_of = pts  # interpolate in real time, so variable frame rate footage is handled correctly
    gt, gr, gc, gf = time_of[tf[good]], r[good], c[good], foc[good]
    ra, ca = interpolate_poses(gt, gr, gc, time_of[frames])
    fa = np.interp(time_of[frames], gt, gf)
    status = np.full(len(frames), INTERPOLATED)
    err = np.full(len(frames), np.nan)
    inl = np.zeros(len(frames), int)
    pos = tf - first
    status[pos[good]] = np.where(is_key[good], KEYFRAME, SOLVED)
    err[pos], inl[pos] = med, n_in
    gi = np.sort(pos[good])
    status[:gi[0]] = UNSOLVED
    status[gi[-1] + 1:] = UNSOLVED
    step = st.meta.get("step", 1)
    # Interpolating across lost frames is a guess once the gap is longer than about a quarter second.
    max_gap = max(3 * step, int(0.25 * info["fps"]))
    for g0, g1 in zip(gi[:-1], gi[1:]):
        if g1 - g0 > max_gap:
            status[g0 + 1:g1] = UNSOLVED
    check = None
    tail = int(last - tf[good][-1])
    if 0 < tail < step and geo[2] is not None:
        # The range rarely ends exactly on a tracked frame. Follow the points through the remaining frames.
        _solve_gaps(st, info, pts, tf[good], [], ra, ca, fa, status, err, inl, first, k, ctx, geo, px, None, tail_to=last)
    if step > 1 and good.sum() >= 8:
        # Leave-one-out: predict each solved frame from its neighbors and measure the image error.
        check = _interpolation_error(k, gt, gr, gc, geo[1])
        bound = 0.75 * max(1, px)
        bad = np.flatnonzero(check > bound)
        if len(bad) and s.refine_fast_gaps:
            _solve_gaps(st, info, pts, tf[good], bad, ra, ca, fa, status, err, inl, first, k, ctx, geo, px, check)
    for g0, g1 in _runs(status == UNSOLVED):
        ctx.warn("unsolved_frames", f"Frames {first + g0}–{first + g1} could not be solved.",
                 "Shorten the range or exclude whatever covers the view in those frames.")
    return dict(frames=frames, r=ra, t=-np.einsum("nij,nj->ni", ra, ca), focal=fa, status=status, error=err, inliers=inl,
                interp=check)


def _interpolation_error(k: Intrinsics, t, r, c, xyz) -> np.ndarray:
    """Pixel error at each solved frame when it is predicted from the others (even from odd and the reverse).

    This spans twice the real gap, so it overestimates the true interpolation error.
    """
    out = np.zeros(len(t))
    center = np.median(xyz, 0)
    for par in (0, 1):
        use = np.arange(len(t)) % 2 == par
        q = ~use & (t > t[use][0]) & (t < t[use][-1])
        rp, cp = interpolate_poses(t[use], r[use], c[use], t[q])
        ang = np.radians(rotation_angle_deg(rp, r[q]))
        d = np.linalg.norm(center - c[q], axis=1)
        out[q] = k.fx * (ang + np.linalg.norm(cp - c[q], axis=1) / np.maximum(d, 1e-6))
    return out


def _solve_gaps(st, info, pts, good_frames, bad, ra, ca, fa, status, err, inl, first, k, ctx, geo, px, check,
                tail_to: int | None = None) -> None:
    """Decode and solve the skipped frames around fast or shaky motion."""
    from studio.media.stream import FrameStream
    from studio.tracking.klt import make_tracker
    pid, xyz, obs_at = geo
    m = st.meta
    size = (m["width"], m["height"])
    sc = np.array([info["width"] / size[0], info["height"] / size[1]])
    want = np.zeros(len(good_frames), bool)
    for j in bad:
        want[max(0, j - 1):j + 1] = True  # gaps on both sides
    runs = [(good_frames[g0], good_frames[min(g1 + 1, len(good_frames) - 1)]) for g0, g1 in _runs(want)]
    if tail_to is not None:
        runs = [(good_frames[-1], tail_to)]
    total = sum(y - x for x, y in runs)
    if check is not None:
        ctx.log(f"Interpolation error reaches {check.max():.2f} px; solving {total} skipped frames")
    solved = set(good_frames.tolist())
    done = 0
    with ctx.stage("Solving fast sections"):
        tr = make_tracker(m["tracker"], window=m["settings"]["window"], levels=m["settings"]["levels"], fb_limit=1.0)
        for x, y in runs:
            tr.reset()
            p = q3 = None
            jj, xx, uu = [], [], []
            for f, g in FrameStream(info, pts, int(x), int(y), 1, size, "gray"):
                ctx.check()
                tr.set_frame(g)
                if f in solved:
                    ids, xy = obs_at(st.position(f))
                    pos = np.searchsorted(pid, ids)
                    pos[pos >= len(pid)] = 0
                    ok = pid[pos] == ids
                    p, q3 = (xy[ok] / sc - 0.5).astype(np.float32), xyz[pos[ok]]
                elif p is not None:
                    q, ok, _ = tr.track(p)
                    p, q3 = q[ok], q3[ok]
                    jj.append(np.full(len(p), f - first)), xx.append(q3), uu.append((p + 0.5) * sc)
                done += 1
                ctx.progress(min(1.0, done / max(1, total)), f"Frame {f}")
            if not jj:
                continue
            j, x3, u2 = np.concatenate(jj), np.concatenate(xx), np.concatenate(uu)
            uniq, idx = np.unique(j, return_inverse=True)
            r0 = ra[uniq]
            t0 = -np.einsum("nij,nj->ni", r0, ca[uniq])
            tripod = not np.any(ca)
            r1, t1, _ = refine_poses(k, r0, t0, idx, x3, u2, scale=max(0.7, px), focal=fa[uniq], fix_translation=tripod)
            if tripod:
                t1[:] = 0
            med, n_in, n, _ = frame_stats(k, r1, t1, idx, x3, u2, fa[uniq], 3 * max(1, px))
            ok = (n_in >= 12) & (n_in > 0.4 * n)
            u = uniq[ok]
            ra[u], ca[u] = r1[ok], -np.einsum("nji,nj->ni", r1[ok], t1[ok])
            status[u], err[u], inl[u] = SOLVED, med[ok], n_in[ok]


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    d = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1))


def _finish_rotation(st, info, pts, first, last, s, out, ctx, a, b, keys, obs, obs_at, rot, motion, static, t_begin, label):
    k, kr, med_px, unc = rot
    w = info["width"]
    px = w / 1920
    # Average viewing ray of every track, placed on a sphere. Its radius carries no information.
    radius = 10.0
    ids = np.concatenate([o[0] for o in obs])
    uv = np.concatenate([o[1] for o in obs])
    fi = np.concatenate([np.full(len(o[0]), i) for i, o in enumerate(obs)])
    d = np.concatenate([k.undistort_normalized(k.pixel_to_normalized(uv)), np.ones((len(uv), 1))], 1)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    d = np.einsum("nji,nj->ni", kr[fi], d)
    uid, inv, cnt = np.unique(ids, return_inverse=True, return_counts=True)
    m = np.stack([np.bincount(inv, d[:, c]) for c in range(3)], 1)
    xyz = m / np.linalg.norm(m, axis=1, keepdims=True) * radius
    with ctx.stage("Solving every frame"):
        ti = np.arange(a, b + 1)
        idx, pi, uvt = _collect(ti, obs_at, uid, 400)
        r0, _ = interpolate_poses(st.frames[keys].astype(float), kr, np.zeros((len(keys), 3)), st.frames[ti].astype(float))
        r1, t1, foc = refine_poses(k, r0, np.zeros((len(ti), 3)), idx, xyz[pi], uvt, scale=max(0.7, px), fix_translation=True)
        t1[:] = 0
        med, n_in, n_obs, e = frame_stats(k, r1, t1, idx, xyz[pi], uvt, foc, 3 * max(1, px))
        good = (n_in >= 8) & (n_in >= 0.35 * np.maximum(n_obs, 1))
        if good.sum() < 2:
            raise StudioError("solve_failed", "The camera rotation could not be confirmed.", "Exclude moving objects and solve again.")
    res = _all_frames(st, info, pts, first, last, ti, r1, t1, foc, good, np.isin(ti, keys), med, n_in, k, ctx, s,
                      (uid, xyz, obs_at), px)
    inl = e < 3 * max(1, px)
    if static:
        ctx.warn("static_camera", "The camera does not move in this range.",
                 "Focal length cannot be measured from a still camera. Enter it if you know it.")
    else:
        ctx.warn("low_parallax", "Insufficient parallax for reliable translation estimation. Solved as a tripod shot.",
                 "The rotation is usable. Point distances are not real, so depth-based occlusion is unavailable.")
    okc = np.bincount(pi[inl], minlength=len(uid))
    seen = np.bincount(pi, minlength=len(uid))
    perr = np.bincount(pi[inl], e[inl], len(uid)) / np.maximum(okc, 1)
    keep = (okc > 0.5 * seen) & (seen > 0)
    return _write(out, info, st, s, ctx, res, k, None, None if static else unc,
                  dict(ids=uid[keep], xyz=xyz[keep], err=perr[keep], length=cnt[keep], angle=np.zeros(keep.sum()),
                       conf=np.full(keep.sum(), 0.3)),
                  "static" if static else "tripod", motion, len(keys), len(keys), float(np.median(e[inl])),
                  float(np.sqrt(np.mean(e[inl] ** 2))), float(inl.mean()), 0.0, t_begin, label)


def focal_confidence(kind: str, mode: str, unc: float | None) -> str:
    if mode == "fixed":
        return "given"
    if kind == "static":
        return "unknown"
    if unc is None:
        return "not measured"
    return "high" if unc < 0.01 else "medium" if unc < 0.05 else "low"


def _write(out: Path, info, st, s, ctx, res, k: Intrinsics, zoom_focal, unc, points, kind, motion, n_keys, n_reg,
           median, rms, inlier_ratio, parallax, t_begin, label, readout: float = 0.0,
           fit_px: float | None = None) -> dict:
    status = res["status"]
    if unc is not None and not np.isfinite(unc):
        unc = None
    if unc is not None and s.focal_mode in ("auto", "approx"):
        # The statistical uncertainty assumes a perfect lens and shutter model. Real footage has errors that no model
        # covers; against measured cameras the focal length was off by up to about 50 times the relative image error.
        unc = float(np.hypot(unc, 50 * (fit_px or median) / info["width"]))
    solved = float(np.mean(status != UNSOLVED))
    fc = focal_confidence(kind, s.focal_mode, unc)
    if fc == "low":
        ctx.warn("focal_uncertain", f"The focal length is only known to about ±{100 * unc:.0f}%.",
                 "Little parallax or a flat scene causes this. Enter the real focal length if you know it.")
    # Quality combines what was measured: coverage, error and agreement. It is not a probability.
    q = solved * np.clip(1.25 - median / (1.6 * max(1, info["width"] / 1920)), 0, 1) * np.clip(inlier_ratio * 1.1, 0, 1)
    codes = {w["code"] for w in ctx.warnings}
    if fc == "low" or "focal_ambiguous" in codes:
        q = min(q, 0.7)
    if "unreliable_solve" in codes:
        q = min(q, 0.3)
    quality = "good" if q > 0.75 else "usable" if q > 0.45 else "poor"
    meta = {
        "id": out.name, "label": label, "created": time.time(), "kind": kind, "intrinsics": k.to_dict(),
        "focal_uncertainty": unc, "focal_confidence": fc, "settings": asdict(s), "motion": motion,
        "metrics": {"median_px": round(median, 4), "rms_px": round(rms, 4), "inlier_ratio": round(inlier_ratio, 4),
                    "points": int(len(points["ids"])), "keyframes": n_keys, "keyframes_registered": n_reg,
                    "frames": len(status), "solved_ratio": round(solved, 4), "parallax_deg": round(parallax, 3), "readout": round(readout, 3),
                    "interpolated": int((status == INTERPOLATED).sum()),
                    "interpolation_px": None if res["interp"] is None else round(float(np.percentile(res["interp"], 95)), 3),
                    "quality": quality, "score": round(float(q), 3)},
        "warnings": ctx.warnings, "tracking": {k2: st.meta.get(k2) for k2 in ("tracker", "decoder", "step", "width", "height")},
        "track_folder": st.folder.name, "seconds": round(time.perf_counter() - t_begin, 2), "timings": dict(ctx.timings),
        "zoom": zoom_focal is not None,
    }
    tmp = out.with_name(f".{out.name}.partial")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    np.savez(tmp / "camera.npz", frames=res["frames"], r_wc=res["r"], t_wc=res["t"], focal=res["focal"], status=status,
             error=res["error"], inliers=res["inliers"], pts=np.zeros(0))
    np.savez(tmp / "points.npz", **points)
    write_json(tmp / "solve.json", meta)
    shutil.rmtree(out, ignore_errors=True)
    tmp.replace(out)
    return meta


class Solve:
    """A finished solve loaded from its folder."""

    def __init__(self, folder: Path):
        from studio.storage.files import read_json
        self.folder = Path(folder)
        self.meta = read_json(self.folder / "solve.json")
        if self.meta is None:
            raise StudioError("solve_missing", "The files of this solve are missing.", "Run the solve again.")
        self.k = Intrinsics.from_dict(self.meta["intrinsics"])
        with np.load(self.folder / "camera.npz") as z:
            self.frames, self.r, self.t, self.focal = z["frames"], z["r_wc"], z["t_wc"], z["focal"]
            self.status, self.error, self.inliers = z["status"], z["error"], z["inliers"]
        with np.load(self.folder / "points.npz") as z:
            self.point_ids, self.xyz, self.point_err = z["ids"], z["xyz"], z["err"]
            self.length, self.angle, self.conf = z["length"], z["angle"], z["conf"]
            self.rgb = z["rgb"] if "rgb" in z else np.full((len(self.xyz), 3), 200, np.uint8)

    @property
    def centers(self) -> np.ndarray:
        return -np.einsum("nji,nj->ni", self.r, self.t)

    def index(self, frame: int) -> int:
        return int(np.clip(frame - self.frames[0], 0, len(self.frames) - 1))

    def intrinsics(self, i: int) -> Intrinsics:
        from dataclasses import replace
        f = float(self.focal[i])
        return replace(self.k, fx=f, fy=f * self.k.fy / self.k.fx)

    def project(self, i: int, xyz: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Pixels and camera depth of points at solve frame i."""
        pc = (self.xyz if xyz is None else xyz) @ self.r[i].T + self.t[i]
        return self.intrinsics(i).project_camera(pc), pc[:, 2]
