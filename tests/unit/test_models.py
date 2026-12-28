import functools
import hashlib
import json
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

from studio.ai import models, runtime
from studio.core.errors import StudioError


class Quiet(SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass


@pytest.fixture
def served(tmp_path, monkeypatch):
    web = tmp_path / "web"
    web.mkdir()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=str(web)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setattr(models, "URL", f"http://127.0.0.1:{srv.server_port}")
    monkeypatch.setenv("VFX_STUDIO_MODELS", str(tmp_path / "models"))

    def publish(data: bytes, sha: str = ""):
        (web / "toy.a.onnx").write_bytes(data)
        spec = models.ModelSpec("toy", "depth", "Toy", "", "MIT", "", {"a.onnx": (len(data), sha or hashlib.sha256(data).hexdigest())})
        monkeypatch.setitem(models.MODELS, "toy", spec)
    yield publish
    srv.shutdown()


def test_models_are_downloaded_and_checked(served):
    served(b"x" * 5000)
    assert not models.is_installed("toy")
    d = models.download("toy")
    assert models.is_installed("toy") and (d / "a.onnx").stat().st_size == 5000 and not list(d.glob("*.part"))


def test_wrong_checksums_are_refused(served):
    served(b"x" * 100, sha="0" * 64)
    with pytest.raises(StudioError) as e:
        models.download("toy")
    assert "checksum" in e.value.message and not models.is_installed("toy")


def test_every_model_names_its_license_and_page():
    for m in models.MODELS.values():
        assert m.license in ("Apache-2.0", "MIT") and m.page.startswith("https://") and all(len(h) == 64 for _, h in m.files.values()), m.id
    assert {m.task for m in models.MODELS.values() if m.included} == {"segmentation", "depth", "lens", "kinds"}


def test_a_graphics_card_that_is_wrong_or_slow_is_not_used(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, "app_home", lambda: tmp_path)
    monkeypatch.setattr(runtime, "provider", lambda: "Pretend")
    f = tmp_path / "g.onnx"
    f.write_bytes(b"graph")
    opened, factor = [], [1.0]

    class Fake:
        outputs = ["y"]

        def __init__(self, path, sizes=None, gpu=True):
            self.gpu = "Pretend" if gpu else None
            opened.append(gpu)

        def __call__(self, **x):
            import time
            time.sleep(0.001 if self.gpu else 0.01)
            return {"y": np.ones(4, np.float32) * (factor[0] if self.gpu else 1)}

    monkeypatch.setattr(runtime, "Graph", Fake)
    for wrong, used in ((1.0, True), (1.5, False), (float("nan"), False)):
        factor[0] = wrong
        (tmp_path / "gpu-check.json").unlink(missing_ok=True)
        assert (runtime.trusted("m", f, None, {}).gpu is not None) == used
        assert json.loads((tmp_path / "gpu-check.json").read_text())["models"]["m"]["gpu"] == used
        n = len(opened)
        assert (runtime.trusted("m", f, None, {}).gpu is not None) == used
        assert len(opened) == n + 1, "the verdict is remembered"


def test_only_files_of_older_versions_are_removed(tmp_path, monkeypatch):
    monkeypatch.setenv("VFX_STUDIO_HOME", str(tmp_path))
    monkeypatch.setenv("VFX_STUDIO_MODELS", str(tmp_path / "models"))
    old, both, new = (tmp_path / "models" / n for n in ("depth-anything-v2-small", "sam2.1-small", "sam2.1-base-plus"))
    for d, names in ((old, ["model.safetensors", "config.json", "verified.json"]), (both, ["model.safetensors", "encode.onnx"]), (new, ["encode.onnx", "verified.json"]),
                     (tmp_path / "gpu-runtime" / "torch", ["x.dll"])):
        d.mkdir(parents=True)
        for n in names:
            (d / n).write_bytes(b"12345")
    (tmp_path / "recent.json").write_text("[]")
    assert models.drop_old_files() == 15
    left = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*") if p.is_file())
    assert left == ["models/sam2.1-base-plus/encode.onnx", "models/sam2.1-base-plus/verified.json", "models/sam2.1-small/encode.onnx", "recent.json"]
    assert models.drop_old_files() == 0
