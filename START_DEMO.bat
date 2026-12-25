@echo off
rem Double-click this file to run the full demo (ML predictions + AI assistant).
rem It asks for your Gemini API key, then starts the app at http://127.0.0.1:8050
setlocal
cd /d "%~dp0"
call "%~dp0START_WINDOWS.bat" --gemini
echo.
echo The app has stopped. You can close this window.
pause
