@echo off
rem Starts the API and the web page. Install the packages in the venv folder first (see README.md).
cd /d "%~dp0"
if not exist venv\Scripts\python.exe (
    echo The venv folder is missing. Follow "Run it" in README.md first.
    pause
    exit /b 1
)
start "Arabic review sentiment API" cmd /k "venv\Scripts\python.exe app.py"
venv\Scripts\python.exe -m streamlit run UI.py
