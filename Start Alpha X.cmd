@echo off
setlocal
cd /d "%~dp0"
echo Alpha X paper watch. Leave this window open to scan every minute.
echo Press Ctrl+C to stop. No trades are placed.
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -X utf8 -m alpha_lab.watch --watch --open
) else (
    python -X utf8 -m alpha_lab.watch --watch --open
)
if errorlevel 1 pause
