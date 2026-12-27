@echo off
cd /d "%~dp0.."
if exist "dist\Oblique\Oblique.exe" (
    start "" "dist\Oblique\Oblique.exe"
) else if exist ".venv\Scripts\pythonw.exe" (
    start "" ".venv\Scripts\pythonw.exe" "src\oblique_desktop.py"
) else (
    python "src\oblique_desktop.py"
)
