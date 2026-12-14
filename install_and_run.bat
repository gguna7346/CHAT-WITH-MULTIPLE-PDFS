@echo off
cd /d C:\Users\Guna\Downloads\GUNAMajor

REM Activate virtual environment
call .venv\Scripts\activate.bat

REM Install dependencies from pyproject.toml
echo Installing dependencies...
pip install -e .

REM Run streamlit
echo.
echo Starting Streamlit...
streamlit run main.py

pause
