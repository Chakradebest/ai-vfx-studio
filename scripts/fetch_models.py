"""Put the models that come with the app into assets/models. Needed once after cloning, and before packaging.

uv run python scripts/fetch_models.py [model ids]
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> None:
    from studio.ai.models import BUNDLED, MODELS, download
    for m in sys.argv[1:] or [m.id for m in MODELS.values() if m.included]:
        download(m, folder=BUNDLED)
        sys.stdout.write(f"{m}: ready\n")


if __name__ == "__main__":
    main()
