@echo off
REM Launch the Dentivue Streamlit app from the project folder.
setlocal
cd /d "%~dp0.."
python -m streamlit run app.py --server.port 8501 --browser.gatherUsageStats false
endlocal
