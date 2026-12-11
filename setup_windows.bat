@echo off
setlocal
cd /d "%~dp0"
echo =====================================================
echo FibroLens AI - Windows dependency setup
echo =====================================================
where py >nul 2>nul
if errorlevel 1 (
  echo Python Launcher not found. Install Python 3.11 from https://www.python.org/downloads/release/python-3119/
  pause
  exit /b 1
)
py -3.11 --version >nul 2>nul
if errorlevel 1 (
  echo Python 3.11 is required for the pinned TensorFlow 2.18 runtime.
  echo Install Python 3.11, then run this file again.
  pause
  exit /b 1
)
if not exist "backend\.venv\Scripts\python.exe" (
  py -3.11 -m venv backend\.venv
)
call backend\.venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r backend\requirements.txt
if errorlevel 1 (
  echo Backend dependency installation failed. See the error above.
  pause
  exit /b 1
)
where npm >nul 2>nul
if errorlevel 1 (
  echo Node.js 20.19+ or 22.12+ with npm is required. Install from https://nodejs.org/
  pause
  exit /b 1
)
npm install
if errorlevel 1 (
  echo Frontend dependency installation failed. See the error above.
  pause
  exit /b 1
)
echo.
echo Setup complete. Double-click start_windows.bat to run FibroLens AI.
pause
