' Starts JARVIS hidden in the background (no window). Say "Hey Jarvis" to talk.
' Stop it with stop_jarvis.bat, or say "Hey Jarvis, goodbye".
Set fso = CreateObject("Scripting.FileSystemObject")
folder = fso.GetParentFolderName(WScript.ScriptFullName)
Set shell = CreateObject("WScript.Shell")
shell.CurrentDirectory = folder
shell.Run """" & folder & "\.venv\Scripts\pythonw.exe"" -m jarvis --background", 0, False
