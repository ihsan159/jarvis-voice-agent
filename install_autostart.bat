@echo off
REM Makes JARVIS start by itself, hidden, every time you sign in to Windows.
cd /d "%~dp0"
set "STARTUP=%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup"
> "%STARTUP%\JARVIS.vbs" echo CreateObject("WScript.Shell").Run """%~dp0jarvis_background.vbs""", 0, False
if not exist "%STARTUP%\JARVIS.vbs" (
  echo Could not add JARVIS to startup.
  pause
  exit /b 1
)
echo Done. JARVIS will start in the background every time you sign in.
echo Starting it now... say "Hey Jarvis" in about 20 seconds.
wscript.exe "%~dp0jarvis_background.vbs"
pause
