@echo off
REM Stops the background JARVIS.
cd /d "%~dp0"
if not exist "data\jarvis.pid" (
  echo JARVIS is not running in the background.
  goto :end
)
set /p PID=<data\jarvis.pid
taskkill /PID %PID% /F >nul 2>&1 && echo JARVIS stopped. || echo JARVIS was not running.
del "data\jarvis.pid" >nul 2>&1
:end
timeout /t 3 >nul
