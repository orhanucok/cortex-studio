@echo off
rem Cortex Studio - tek tikla baslatma
chcp 65001 >nul
cd /d "%~dp0CortexStudio"
if not exist "%~dp0.venv\Scripts\python.exe" (
  echo [HATA] Sanal ortam bulunamadi: %~dp0.venv
  pause
  exit /b 1
)
echo Cortex Studio baslatiliyor... Tarayici otomatik acilacak: http://localhost:8501
echo Kapatmak icin bu pencerede Ctrl+C.
start "" /b cmd /c "timeout /t 4 >nul && start http://localhost:8501"
"%~dp0.venv\Scripts\python.exe" -m streamlit run app.py --server.port 8501
pause
