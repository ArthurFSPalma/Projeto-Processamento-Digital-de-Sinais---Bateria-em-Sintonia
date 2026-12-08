@echo off
cd /d "%~dp0"
if exist .venv\Scripts\python.exe (
 .venv\Scripts\python.exe servidor.py
) else if exist "..\entrega_grupo\Projeto-Processamento-Digital-de-Sinais---Bateria-em-Sintonia-main\.venv\Scripts\python.exe" (
 "..\entrega_grupo\Projeto-Processamento-Digital-de-Sinais---Bateria-em-Sintonia-main\.venv\Scripts\python.exe" servidor.py
) else (
 python servidor.py
)
pause
