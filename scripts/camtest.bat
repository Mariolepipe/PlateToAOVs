@echo off
rem  Camera test: a model's camera against your Nuke CameraTracker camera.
rem    camtest.bat --model vggt_omega --frames "C:\plates\shot.####.png" --first 1050 --last 1150 --nk "C:\plates\track.nk"
rem    camtest.bat --model da3 ...         (same arguments)
rem    camtest.bat --model vipe --vipe-results "C:\vipe_results" ...   (ViPE run on its own: github.com/nv-tlabs/vipe)
rem  Results: camtest\ next to the .nk (camera .nk to paste, P EXRs, .ply, report, comparison graph).
cd /d "%~dp0.."
if not exist ".venv\Scripts\python.exe" (
  echo Run setup.bat first.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m pta.camtest %*
if errorlevel 1 pause
