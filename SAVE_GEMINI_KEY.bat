@echo off
rem Run this ONCE. It stores your Gemini API key in your Windows user account
rem as the GEMINI_API_KEY environment variable, so the app never asks again.
rem The key is typed hidden and is never shown or saved in command history.
setlocal
echo.
echo  Saving your Gemini API key for this Windows user account.
echo  Nothing will appear as you type - that is normal.
echo.
powershell.exe -NoLogo -NoProfile -Command "$k = Read-Host 'Paste your Gemini API key' -AsSecureString; if ($k.Length -eq 0) { Write-Host ''; Write-Host ' Nothing entered. Key was NOT saved.'; exit 1 }; $p = ([System.Management.Automation.PSCredential]::new('gemini', $k)).GetNetworkCredential().Password; [Environment]::SetEnvironmentVariable('GEMINI_API_KEY', $p, 'User'); Write-Host ''; Write-Host ' Saved. Close any open terminal windows, then start the app normally.'"
echo.
pause
