@echo off
REM Shows the background JARVIS conversation live (closing this window does not stop JARVIS).
cd /d "%~dp0"
title JARVIS - live conversation
if not exist "data\jarvis.log" (
  echo No log yet. Start JARVIS with jarvis_background.vbs first.
  pause
  exit /b 0
)
powershell -NoProfile -Command "Get-Content 'data\jarvis.log' -Tail 40 -Wait"
