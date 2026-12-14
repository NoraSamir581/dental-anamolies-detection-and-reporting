@echo off
REM Run the complete pytest suite.
setlocal
cd /d "%~dp0.."
python -m pytest -q
endlocal
