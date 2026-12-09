@echo off
cd /d "%~dp0"
if exist .venv\Scripts\python.exe (
 .venv\Scripts\python.exe servidor.py --port 8770
) else if exist "..\entrega_grupo\Projeto-Processamento-Digital-de-Sinais---Bateria-em-Sintonia-main\.venv\Scripts\python.exe" (
 "..\entrega_grupo\Projeto-Processamento-Digital-de-Sinais---Bateria-em-Sintonia-main\.venv\Scripts\python.exe" servidor.py --port 8770
) else (
 python servidor.py --port 8770
)
pause
