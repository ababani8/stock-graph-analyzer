@echo off
rem Called by Windows Task Scheduler (scripts/live_b_schedule.ps1): live_b_run.cmd premarket | close
rem After the close run it also runs scripts/health_check.py (adds a "Health" section to the report).
rem Runs every live paper bot in scripts/live_bots.py (Rebound, Dip & Rebound, Original, Rebound Select, Rebound Select 50, Rebound Select 100, Rebound Select 50 Swap, Rebound Select 50 Wide, Rebound Select 50 75d).
cd /d "%~dp0.."
set PYTHONUTF8=1
set PYTHONPATH=.
if not exist data\live mkdir data\live
echo ==== %date% %time% %1 >> data\live\run.log
".venv\Scripts\python.exe" -m scripts.live_bots %1 >> data\live\run.log 2>&1
if /I "%1"=="close" ".venv\Scripts\python.exe" -m scripts.health_check >> data\live\run.log 2>&1
