@echo off
cd /d "%~dp0"
".venv-ai\Scripts\python.exe" -m streamlit run app.py --server.address 127.0.0.1 --server.port 8510 --browser.serverAddress 127.0.0.1
if errorlevel 1 pause
