"""Run the whole workflow through the packaged app: import, solve, mask, depth, scene, export, then open the window.

uv run python scripts/check_package.py [--light] [--exe <installed copy>]
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def built(name: str) -> Path:
    return ROOT / "dist" / {"win32": f"{name}/{name}.exe", "darwin": f"{name}.app/Contents/MacOS/{name}"}.get(sys.platform, f"{name}/{name}")


def main() -> None:
    from studio.jobs.services import apply_result
    from studio.storage.project import Project
    a = argparse.ArgumentParser()
    a.add_argument("--light", action="store_true")
    a.add_argument("--home", type=Path, help="data folder to use instead of a new empty one")
    a.add_argument("--exe", type=Path, help="an installed copy to check instead of dist/")
    a = a.parse_args()
    exe = str(a.exe or built("VFX Studio Light" if a.light else "VFX Studio"))
    tmp = Path(tempfile.mkdtemp())
    home = a.home or tmp / "home"
    # A minimal PATH proves that the package brings what it needs, FFmpeg included.
    keep = os.environ["PATH"] if sys.platform == "win32" else "/usr/bin:/bin"
    if sys.platform == "win32":
        keep = os.pathsep.join(p for p in keep.split(os.pathsep) if "windows" in p.lower())
    env = {**os.environ, "VFX_STUDIO_HOME": str(home), "PATH": keep}
    p = Project.create(tmp, "packaged")
    err = open(tmp / "worker_stderr.txt", "w")
    w = subprocess.Popen([exe, "--worker"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True, encoding="utf-8",
                         env=env, cwd=tmp)

    def fail(why: str) -> None:
        sys.stdout.write(why + "\n" + (tmp / "worker_stderr.txt").read_text(errors="replace")[-3000:])
        w.kill()
        raise SystemExit(1)

    if json.loads(w.stdout.readline() or "{}").get("type") != "ready":
        fail("The worker did not start")

    def job(name: str, q: dict) -> dict:
        t = time.time()
        w.stdin.write(json.dumps({"id": name, "job": name, "project": str(p.root), "params": q}) + "\n")
        w.stdin.flush()
        while line := w.stdout.readline():
            e = json.loads(line)
            if e["type"] == "result":
                sys.stdout.write(f"{name}: {time.time() - t:.1f} s {json.dumps(e.get('timings'))}\n")
                sys.stdout.flush()
                apply_result(p, e["result"])
                return e["result"]
            if e["type"] == "error":
                fail(f"{name}: {json.dumps(e)[:3000]}")
        fail(f"{name}: the worker ended with code {w.poll()}")

    job("import_media", {"path": str(ROOT / "examples/courtyard/courtyard.mp4")})
    r = job("solve", {})["solve"]
    sys.stdout.write(json.dumps({"kind": r["kind"], **{k: r["metrics"][k] for k in ("quality", "rms_px", "solved_ratio")}}) + "\n")
    if r["kind"] != "free":
        fail(f"unexpected solve: {r}")
    x = p.new_layer("wall")
    p.save()
    job("depth", {"preset": "preview"})
    job("mask_predict", {"layer": x.id, "frame": 45, "points": [[0.5, 0.5, 1]], "box": None, "engine": "auto"})
    m = p.path("cache", "preview", f"{x.id}.png")
    key = p.path("masks", x.id, "key", "000045.png")
    key.parent.mkdir(parents=True, exist_ok=True)
    key.write_bytes(m.read_bytes())
    p.data["range"] = [30, 60]
    p.save()
    if job("mask_propagate", {"layer": x.id})["propagation"]["engine"] != "edgetam":
        fail("The mask model did not come with the package")
    p.data["range"] = None
    p.save()
    n = job("build_scene", {"preset": "preview", "views": 8})["model"]["facts"]["count"]
    sys.stdout.write(f"scene: {n} objects\n")
    job("export", {})
    w.stdin.write('{"quit": true}\n')
    w.stdin.flush()
    if w.wait(30) != 0:
        fail("The worker did not end cleanly")

    # What Blender asks for: a video from its file to a scene, then something in it that moves.
    def ask(name: str, q: dict, project: str = "") -> dict:
        t, status = time.time(), tmp / f"{name}.jsonl"
        subprocess.run([exe, "--job", name, *(["--project", project] if project else []), "--params", json.dumps(q), "--status", str(status)], env=env, cwd=tmp, timeout=1500)
        e = json.loads(status.read_text(encoding="utf-8").splitlines()[-1])
        if e["type"] != "result":
            fail(f"{name}: {json.dumps(e)[:3000]}\n{(home / 'worker.log').read_text(encoding='utf-8')[-3000:]}")
        sys.stdout.write(f"{name} for Blender: {time.time() - t:.1f} s\n")
        sys.stdout.flush()
        return e["result"]

    if not a.exe:  # an installed copy is the same program
        video = tmp / "crate.mp4"
        video.write_bytes((ROOT / "examples/plaza/crate.mp4").read_bytes())
        r = ask("track_video", {"video": str(video)})
        d = ask("track_move", {"frame": 0, "box": [0.48, 0.55, 0.72, 0.86], "export": str(Path(r["scenes"][0]["path"]).parent)}, r["project"])["move"]
        sys.stdout.write(json.dumps({"size": [round(v, 2) for v in d["size"]], "error_px": d["facts"]["error_px"], "still": d["facts"]["still"]}) + "\n")
        if not d["facts"]["error_px"] or d["facts"]["error_px"] > 1 or not 0.7 < max(d["size"]) < 1.3:
            fail(f"The moving crate was not measured well: {d['facts']}")
    g = subprocess.Popen([exe, str(p.root)], env=env)
    time.sleep(12)
    alive = g.poll() is None
    g.terminate()
    g.wait(20)
    log = (home / "app.log").read_text(encoding="utf-8") if (home / "app.log").exists() else ""
    if not alive or "Traceback" in log:
        fail(f"The window failed: {log[-3000:]}")
    sys.stdout.write("window: opened\nThe package works.\n")


if __name__ == "__main__":
    main()
