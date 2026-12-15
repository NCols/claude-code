@echo off
rem Song Dissector launcher: starts the local server and opens the browser.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0start.ps1" %*
