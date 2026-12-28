#!/bin/sh
# Starts the studio from source on macOS and Linux. The first start installs everything.
cd "$(dirname "$0")" || exit 1
if [ ! -x .venv/bin/python ]; then
  command -v uv >/dev/null || { echo "Install uv first: https://docs.astral.sh/uv/"; exit 1; }
  uv sync --extra gpu && uv run --no-sync python scripts/fetch_models.py || exit 1
fi
exec .venv/bin/python -m studio "$@"
