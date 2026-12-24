# Adds "VFX Studio" to the Start menu, for running from source. The installer from the releases page does this by itself.
# Run: powershell -ExecutionPolicy Bypass -File scripts\add_to_start_menu.ps1
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
$python = Join-Path $root ".venv\Scripts\pythonw.exe"
if (-not (Test-Path $python)) { throw "Start the studio once with 'Start VFX Studio.cmd' first." }
$link = Join-Path ([Environment]::GetFolderPath("Programs")) "VFX Studio.lnk"
$s = (New-Object -ComObject WScript.Shell).CreateShortcut($link)
$s.TargetPath = $python
$s.Arguments = "-m studio"
$s.WorkingDirectory = $root
$s.IconLocation = Join-Path $root "assets\icon.ico"
$s.Description = "Camera tracking, masking and depth for Blender"
$s.Save()
Write-Output "Added: $link"
