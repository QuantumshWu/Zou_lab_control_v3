@echo off
rem The addressing card's playback probe in one click (docs\devices\BIAOZHANG_ADDRESSING.md section 8.1):
rem which step makes a started sequence play once. Close v3 first (or close the card in the Device Manager).
setlocal DisableDelayedExpansion
for %%I in ("%~dp0..\..") do set "ZLC_HOME=%%~fI"
set "ZLC_PYTHON=%ZLC_HOME%\.tools\science-env\Scripts\python.exe"
if not exist "%ZLC_PYTHON%" (
  echo The science environment is missing: run bin\scripts\install_requirements.bat first.
  pause
  exit /b 1
)
chcp 65001 >nul
set "PYTHONIOENCODING=utf-8"
"%ZLC_PYTHON%" "%ZLC_HOME%\tools\addressing_playback_probe.py" %*
set "ZLC_STATUS=%ERRORLEVEL%"
echo.
pause
exit /b %ZLC_STATUS%
