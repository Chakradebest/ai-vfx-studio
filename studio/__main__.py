import sys

from studio.gpu.runtime import activate

activate()  # before anything imports torch

from studio.app.main import main  # noqa: E402

sys.exit(main())
