@echo off
title Prepare BiasFormer
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  python -m venv .venv
  if errorlevel 1 goto failed
)
".venv\Scripts\python.exe" -m pip install -r requirements-integration.txt
if errorlevel 1 goto failed
if exist "output\final\demo\demo.json" (
  ".venv\Scripts\python.exe" scripts\verify_demo.py
  if errorlevel 1 goto failed
  goto prepared
)
".venv\Scripts\python.exe" scripts\setup_final_demo.py
if errorlevel 1 goto failed
:prepared
echo.
echo Preparation complete. Open Launch_BiasFormer.bat to demonstrate the project.
pause
exit /b 0
:failed
echo.
echo Preparation failed. Read the error above before retrying.
pause
exit /b 1
