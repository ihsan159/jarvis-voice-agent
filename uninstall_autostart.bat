@echo off
REM Stops JARVIS from starting when you sign in (does not delete anything else).
del "%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup\JARVIS.vbs" >nul 2>&1
echo JARVIS will no longer start automatically.
pause
