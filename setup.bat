@echo off
cd /d "%~dp0"
where python >nul 2>nul
if errorlevel 1 (
  echo Python is not installed. Installing it now with winget...
  winget install -e --id Python.Python.3.12 --accept-package-agreements --accept-source-agreements
  echo.
  echo Done. Now CLOSE this window and double-click setup.bat again so Windows sees Python.
  pause
  exit /b 1
)
python setup_wizard.py
echo.
pause
