@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (
  echo Installing. This happens once and downloads about 1 GB.
  (uv sync --extra gpu && uv run --no-sync python scripts\fetch_models.py) || (echo Installation failed. See docs\installation.md & pause & exit /b 1)
)
start "" ".venv\Scripts\pythonw.exe" -m studio %*
