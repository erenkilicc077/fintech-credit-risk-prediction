@echo off
setlocal
pushd "%~dp0" || goto folder_error
set "PY=%~dp0.venv-ai\Scripts\python.exe"
if not exist "%~dp0app.py" goto folder_error
if not exist "%PY%" goto env_error
if not exist "%~dp0models\credit_risk_model.joblib" goto model_error
"%PY%" -c "from urllib.request import build_opener,ProxyHandler; r=build_opener(ProxyHandler({})).open('http://127.0.0.1:8510/_stcore/health',timeout=1); raise SystemExit(r.read().strip()!=b'ok')" 2>nul
if not errorlevel 1 goto running
echo Risk Lab - http://127.0.0.1:8510
"%PY%" -m streamlit run "%~dp0app.py" --server.address 127.0.0.1 --server.port 8510 --browser.serverAddress 127.0.0.1
if errorlevel 1 goto failed
goto done

:running
echo Risk Lab - http://127.0.0.1:8510
start "" "http://127.0.0.1:8510"
goto done

:folder_error
echo app.py bulunamadi. ZIP dosyasini tamamen cikarin ve proje klasorundeki start.cmd dosyasini acin.
goto failed

:env_error
echo Python ortami bulunamadi: "%PY%"
echo ZIP dosyasi sanal ortam icermez. Kurulu proje klasorundeki start.cmd dosyasini acin.
echo Yeni kurulum icin README.md - Local Turkish dashboard bolumune bakin.
goto failed

:model_error
echo Model bulunamadi: "%~dp0models\credit_risk_model.joblib"
echo Kurulu proje klasorunu acin veya README.md - Run locally adimlarini izleyin.
goto failed

:failed
echo Klasor: "%~dp0"
pause
exit /b 1

:done
popd
exit /b 0
