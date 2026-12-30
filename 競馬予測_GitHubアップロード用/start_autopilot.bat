@echo off
cd /d "%~dp0"
set "PATH=%~dp0.venv;%~dp0.venv\Library\bin;%~dp0.venv\Scripts;%PATH%"
echo ============================================================
echo  Starting JRA Keiba Auto-Pilot Daemon...
echo ============================================================
if exist ".\.venv\python.exe" goto RUN_CONDA
if exist ".\.venv\Scripts\python.exe" goto RUN_VENV
python auto_pilot.py --daemon
goto END

:RUN_CONDA
".\.venv\python.exe" auto_pilot.py --daemon
goto END

:RUN_VENV
".\.venv\Scripts\python.exe" auto_pilot.py --daemon

:END
echo.
pause
