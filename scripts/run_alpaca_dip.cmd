@echo off
rem Called by Windows Task Scheduler: Momentum close dip bot on the Alpaca paper account.
rem   Mon-Fri 21:15 Israel: normal days (waits until 15:56 New York, then sends market orders)
rem   Mon-Fri 19:00 Israel with --early-only: trades only on early-close days (13:00 New York)
cd /d "%~dp0.."
set PYTHONUTF8=1
set PYTHONPATH=.
if not exist data\live\alpaca_dip mkdir data\live\alpaca_dip
echo ==== %date% %time% %* >> data\live\alpaca_dip\task.log
".venv\Scripts\python.exe" -W ignore -m scripts.alpaca_dip_bot %* >> data\live\alpaca_dip\task.log 2>&1
