"""Rebuild examples/courtyard: a small generated clip, solved, masked and exported by the real pipeline."""

import shutil
import sys
import tempfile
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from studio.compositing.matte import MaskFiles, mask_size  # noqa: E402
from studio.diagnostics.synthetic import make_scene, object_mask, write_video  # noqa: E402
from studio.jobs.context import JobContext  # noqa: E402
from studio.jobs.services import JOBS, apply_result  # noqa: E402
from studio.storage.project import Project  # noqa: E402


def main() -> None:
    out = ROOT / "examples" / "courtyard"
    out.mkdir(parents=True, exist_ok=True)
    sc = make_scene("walk", 96, 960, 540, 820.0, fps=24, noise=1.0)
    clip = write_video(sc, out / "courtyard.mp4", crf=20)
    tmp = Path(tempfile.mkdtemp())
    try:
        p = Project.create(tmp, "Courtyard")

        def do(job, **q):
            apply_result(p, JOBS[job](p, q, JobContext()))

        do("import_media", path=str(clip))
        do("solve")
        x = p.new_layer("Wall")
        MaskFiles(p, x.id).write(48, cv2.resize(object_mask(sc, 48, "wall"), mask_size(p.media), interpolation=cv2.INTER_NEAREST), key=True)
        do("mask_propagate", layer=x.id, engine="auto")
        p.data["export"].update(plate="h264", include=["camera", "points", "plate", "masks", "occluders"])
        do("export", target=str(out / "scene"))
        print(p.data["solves"][0]["metrics"])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
