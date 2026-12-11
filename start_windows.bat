@echo off
setlocal
cd /d "%~dp0"
if not exist "backend\.venv\Scripts\python.exe" (
  echo Run setup_windows.bat first.
  pause
  exit /b 1
)
if not exist "node_modules\vite\bin\vite.js" (
  echo Frontend dependencies are missing. Run setup_windows.bat first.
  pause
  exit /b 1
)
start "FibroLens AI - Backend" "%~dp0run_backend_windows.bat"
timeout /t 3 /nobreak >nul
start "FibroLens AI - Frontend" "%~dp0run_frontend_windows.bat"
timeout /t 5 /nobreak >nul
start http://localhost:3000
echo FibroLens AI is starting. Keep both terminal windows open.
