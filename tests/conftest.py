import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(autouse=True)
def memory():
    """As the worker does after every job."""
    from studio.jobs.memory import give_back
    give_back()
    yield
    give_back()


@pytest.fixture(scope="session", autouse=True)
def app_home(tmp_path_factory):
    """Keep tests away from the user's settings, but let them see downloaded models."""
    real = Path(os.environ.get("VFX_STUDIO_HOME") or Path.home() / ".ai-vfx-studio")
    os.environ.setdefault("VFX_STUDIO_MODELS", str(real / "models"))
    os.environ["VFX_STUDIO_HOME"] = str(tmp_path_factory.mktemp("home"))
