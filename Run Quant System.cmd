@echo off
cd /d "%~dp0"
python quant_system.py check
python quant_system.py status
echo.
pause
