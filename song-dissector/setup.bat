@echo off
rem Song Dissector one-command setup (everything is installed inside this folder).
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup.ps1" %*
pause
