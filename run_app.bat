@echo off
cd /d "%~dp0"
echo ============================================================
echo  Starting JRA Keiba Prediction App (Local Fast Mode)...
echo  Opening http://localhost:8501
echo ============================================================
if exist ".\.venv\Scripts\python.exe" goto RUN_VENV
if exist ".\.venv\python.exe" goto RUN_CONDA
python -m streamlit run app.py
goto END

:RUN_VENV
".\.venv\Scripts\python.exe" -m streamlit run app.py
goto END

:RUN_CONDA
".\.venv\python.exe" -m streamlit run app.py

:END
echo.
pause
