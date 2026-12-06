@echo off
cd /d "%~dp0"
if not exist .env (
  echo No .env yet. Run setup.bat first.
  pause
  exit /b 1
)
python telegram_bot.py
echo.
echo Bot stopped.
pause
