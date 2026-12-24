@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (
  echo Installing. This happens once and downloads about 4 GB.
  uv sync --extra ai --extra gpu || (echo Installation failed. See docs\installation.md & pause & exit /b 1)
)
start "" ".venv\Scripts\pythonw.exe" -m studio %*
