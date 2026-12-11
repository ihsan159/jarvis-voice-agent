@echo off
REM JARVIS launcher. Double-click for hands-free voice ("Hey Jarvis").
REM   start_jarvis.bat            voice, wake word
REM   start_jarvis.bat vad        voice, always listening
REM   start_jarvis.bat ptt        voice, push-to-talk with Enter
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Setting up for the first time...
  py -m venv .venv || goto :error
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto :error
)
if "%~1"=="" (
  ".venv\Scripts\python.exe" -m jarvis
) else (
  ".venv\Scripts\python.exe" -m jarvis --mode %1
)
pause
exit /b 0
:error
echo Setup failed. See the messages above.
pause
exit /b 1
