@echo off
title BiasFormer Demonstration
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Run Prepare_BiasFormer.bat once to install and prepare the project.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" scripts\launch_demo.py
if errorlevel 1 pause
