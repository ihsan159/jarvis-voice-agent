@echo off
REM JARVIS in typing mode: you type, JARVIS answers out loud.
cd /d "%~dp0"
".venv\Scripts\python.exe" -m jarvis --text
pause
