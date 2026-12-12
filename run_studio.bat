@echo off
rem Cortex Studio - Windows launcher. Uses .venv next to this file, else ..\.venv, else python on PATH.
chcp 65001 >nul
cd /d "%~dp0"
set "PY=python"
if exist "%~dp0.venv\Scripts\python.exe" set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%~dp0.venv\Scripts\python.exe" if exist "%~dp0..\.venv\Scripts\python.exe" set "PY=%~dp0..\.venv\Scripts\python.exe"
"%PY%" -c "import universal_brain, streamlit" 2>nul
if errorlevel 1 (
  echo [!] Packages missing for %PY%. Install first:
  echo     python -m venv .venv
  echo     .venv\Scripts\python -m pip install -e .
  echo     .venv\Scripts\python -m cortex setup
  pause
  exit /b 1
)
echo Cortex Studio: http://localhost:8501  (Ctrl+C to stop)
start "" /b cmd /c "timeout /t 4 >nul && start http://localhost:8501"
"%PY%" -m cortex studio --port 8501
pause
