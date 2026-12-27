@echo off
setlocal EnableExtensions DisableDelayedExpansion
call "%~dp0env.bat"
if not exist "%~dp0scripts\setup.ps1" exit /b 1
set "PSModuleAnalysisCachePath=%TEMP%\PSModuleAnalysisCache"
powershell.exe -NoLogo -NoProfile -NonInteractive -ExecutionPolicy RemoteSigned -File "%~dp0scripts\setup.ps1" %*
exit /b %ERRORLEVEL%
