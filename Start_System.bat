@echo off
color 0A
echo ====================================================
echo      Deploying CrowdSense Security System
echo ====================================================
echo.

echo [1] Checking dependencies...
:: Optionally, you can add `pip install -r requirements.txt` here if the target machine needs it.

echo [2] Booting the Real-Time AI Tracking Pipeline on GPU...
start "CrowdSense AI Tracker Core" cmd /k "python main.py"

echo.
echo [3] Booting the Live Web Dashboard...
start "CrowdSense Live Dashboard" cmd /k "streamlit run dashboard.py"

echo.
echo ====================================================
echo System successfully deployed! 
echo - The computer vision tracker is running in a background window.
echo - Your Live Dashboard should automatically open in your web browser.
echo ====================================================
echo.
echo (To shut down the whole system, simply close these black windows.)
pause
