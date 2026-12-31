# SPDX-License-Identifier: GPL-3.0-or-later
"""Ask the studio on this computer to do a job for the open scene, such as following something that moves.

Only the installed studio is ever started. An exported scene says which project it came from, never which program to run.
"""

import json
import os
import subprocess
import sys
import tempfile

from . import exchange


def home():
    return os.environ.get("VFX_STUDIO_HOME") or os.path.join(os.path.expanduser("~"), ".ai-vfx-studio")


def command():
    """How to start the studio, or None when it is not installed."""
    try:
        with open(os.path.join(home(), "studio.json"), encoding="utf-8") as f:
            c = json.load(f).get("command")
        if isinstance(c, list) and c and all(isinstance(x, str) for x in c) and os.path.isfile(c[0]):
            return c
    except (OSError, ValueError, AttributeError):
        pass
    for name, linux in (("VFX Studio", "vfx-studio"), ("VFX Studio Light", "vfx-studio-light")):
        for p in {"win32": [os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs", name, name + ".exe"), os.path.join(os.environ.get("ProgramFiles", ""), name, name + ".exe")],
                  "darwin": ["/Applications/%s.app/Contents/MacOS/%s" % (name, name)]}.get(sys.platform, ["/usr/bin/" + linux]):
            if os.path.isfile(p):
                return [p]
    return None


def project_of(root):
    """The project folder an export came from, when it is on this computer."""
    try:
        with open(os.path.join(root, exchange.LINK_NAME), encoding="utf-8") as f:
            p = json.load(f).get("project")
    except (OSError, ValueError, AttributeError):
        p = os.path.dirname(os.path.dirname(os.path.abspath(root)))  # exports from before 0.3 lie in the project folder
    return p if isinstance(p, str) and os.path.isfile(os.path.join(p, "project.json")) else None


class Job:
    """One job of the studio in the background. poll() tells how it is going."""

    def __init__(self, project, name, params):
        fd, self.status = tempfile.mkstemp(prefix="vfx-studio-", suffix=".jsonl")
        os.close(fd)
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "PYTHONNOUSERSITE")}  # Blender's Python is not the studio's
        flags = {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else {}
        self.p = subprocess.Popen([*command(), "--job", name, *(["--project", project] if project else []), "--params", json.dumps(params), "--status", self.status],
                                  stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env, **flags)
        self.text, self.fraction = "Starting the studio", 0.0
        self._at = 0

    def poll(self):
        """None while it runs, then ("result", data) or ("error", text)."""
        ended = self.p.poll() is not None
        end = None
        try:
            with open(self.status, encoding="utf-8") as f:
                f.seek(self._at)
                for line in iter(f.readline, ""):
                    if not line.endswith("\n"):
                        break
                    self._at = f.tell()
                    e = json.loads(line)
                    if e["type"] == "progress":
                        self.text, self.fraction = e["stage"], e["fraction"] or 0.0
                    elif e["type"] == "result":
                        end = "result", e["result"]
                    elif e["type"] in ("error", "cancelled"):
                        end = "error", " ".join(x for x in (e.get("message", "It was stopped."), e.get("hint", "")) if x)
        except (OSError, ValueError):
            pass
        if end is None and ended:
            end = "error", "The studio stopped unexpectedly. Details are in %s." % os.path.join(home(), "worker.log")
        if end:
            self.close()
        return end

    def close(self):
        if self.p.poll() is None:
            try:
                self.p.wait(3)
            except subprocess.TimeoutExpired:
                self.p.kill()
        try:
            os.unlink(self.status)
        except OSError:
            pass

    def cancel(self):
        if self.p.poll() is None:
            self.p.terminate()
        self.close()
