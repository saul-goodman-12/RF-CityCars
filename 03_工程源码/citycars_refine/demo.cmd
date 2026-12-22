@echo off
setlocal
cd /d "%~dp0.."
if not exist ".venv\Scripts\python.exe" (
  echo No Python environment found in the project root. Please see README.md
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -B -u "citycars_refine\run_course.py" demo
if errorlevel 1 (
  echo Inference failed. The printed message above contains the reason.
  pause
  exit /b 1
)
echo Results are in the demo folder printed above.
pause
