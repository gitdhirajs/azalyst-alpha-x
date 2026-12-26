@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" live_plot_runner.py --swap -15 --grid 13 --record
) else (
    python live_plot_runner.py --swap -15 --grid 13 --record
)
pause
