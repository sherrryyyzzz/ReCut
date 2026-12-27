@echo off
setlocal
call "%~dp0env.bat"
if not exist "runtime\python\python.exe" (
  echo Runtime missing. Run setup.bat first.
  pause
  exit /b 1
)
"runtime\python\python.exe" -B -X utf8 run.py %*
if errorlevel 1 pause
