@echo off
rem Live view of the overnight jobs (read-only: it only reads progress files). Close this window any time;
rem the jobs keep running in the background.
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\watch_progress.ps1
