import functools
import hashlib
import json
import threading
import zipfile
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import pytest

from studio.core.errors import StudioError
from studio.gpu import runtime


class Quiet(SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass


@pytest.fixture
def served(tmp_path, monkeypatch):
    web = tmp_path / "web"
    web.mkdir()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=str(web)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setattr(runtime, "LIST", tmp_path / "list.json")
    monkeypatch.setattr(runtime, "app_home", lambda: tmp_path / "home")

    def publish(name: str, files: dict, sha: str | None = None):
        with zipfile.ZipFile(web / name, "w") as z:
            for k, v in files.items():
                z.writestr(k, v)
        data = (web / name).read_bytes()
        (tmp_path / "list.json").write_text(json.dumps([{"name": name, "url": f"http://127.0.0.1:{srv.server_port}/{name}",
                                                         "sha256": sha or hashlib.sha256(data).hexdigest(), "size": len(data)}]))
    yield publish
    srv.shutdown()


def test_gpu_support_is_checked_and_unpacked(served):
    served("a.whl", {"torch/__init__.py": "x = 1"})
    assert not runtime.is_ready()
    out = runtime.download()
    assert runtime.is_ready() and (out / "torch/__init__.py").read_text() == "x = 1"
    assert not list(out.parent.glob("*.part"))


def test_wrong_checksums_and_unsafe_paths_are_refused(served):
    served("a.whl", {"torch/__init__.py": "x"}, sha="0" * 64)
    with pytest.raises(StudioError) as e:
        runtime.download()
    assert "checksum" in e.value.message and not runtime.is_ready()
    served("b.whl", {"../../evil.py": "x"})
    with pytest.raises(StudioError):
        runtime.download()
    assert not runtime.is_ready() and not list(runtime.app_home().parent.glob("evil.py"))
