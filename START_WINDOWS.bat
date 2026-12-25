@echo off
setlocal
cd /d "%~dp0"
if /i "%~1"=="--gemini" goto gemini
if not exist ".venv\Scripts\python.exe" (
  python -m venv .venv
  if errorlevel 1 (
    echo Could not create the environment. Install Python 3.12 and enable Add Python to PATH.
    pause
    exit /b 1
  )
)
if not exist ".venv\demo_ready" (
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
  if errorlevel 1 (
    echo Dependency installation failed. Check the error above and run this file again.
    pause
    exit /b 1
  )
  type nul > ".venv\demo_ready"
)
echo Opening Nutlin-3a Response Explorer at http://127.0.0.1:8050.
echo Keep this window open while using the app. Press Ctrl+C to close it.
".venv\Scripts\python.exe" app.py --open-browser
if errorlevel 1 pause

exit /b

:gemini
powershell.exe -NoLogo -NoProfile -Command "if (-not $env:GEMINI_API_KEY) { $key = Read-Host 'Paste your Gemini API key' -AsSecureString; if ($key.Length -eq 0) { Write-Error 'A Gemini API key is required.'; exit 1 }; $env:GEMINI_API_KEY = ([System.Management.Automation.PSCredential]::new('gemini', $key)).GetNetworkCredential().Password }; & '.\START_WINDOWS.bat'; exit $LASTEXITCODE"
exit /b
