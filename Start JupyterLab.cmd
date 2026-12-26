@echo off
cd /d "%~dp0"
python -m jupyterlab --ServerApp.ip=127.0.0.1 --ServerApp.port=8888 --no-browser quant_lab\01_explore.ipynb
pause
