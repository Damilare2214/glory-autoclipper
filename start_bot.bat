@echo off
cd /d "%~dp0"
if not exist .env (
  echo No .env yet. Run setup.bat first.
  pause
  exit /b 1
)
:loop
python -u telegram_bot.py 2>>bot_error.log
rem exit code 3 = already running elsewhere: do not start another copy
if errorlevel 3 (
  pause
  exit /b 3
)
echo.
echo Bot stopped unexpectedly. Restarting in 10 seconds (close this window to stop). Details: bot_error.log
timeout /t 10 /nobreak >nul
goto loop
