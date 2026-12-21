@echo off
rem  Check the joins of a render made in pieces (also a button in the app, under Advanced settings).
rem  Drag an aovs_ folder (or one of its EXRs) onto this file, or double-click it to pick the folder.
cd /d "%~dp0.."
".venv\Scripts\python.exe" -m pta.seamcheck %1
pause
