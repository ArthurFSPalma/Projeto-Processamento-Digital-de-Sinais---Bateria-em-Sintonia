@echo off
cd /d "%~dp0"
python -m http.server 8767 --bind 127.0.0.1 --directory interface
pause
