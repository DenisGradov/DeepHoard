@echo off
rem DeepHoard: double-click to start. Nothing has to be installed beforehand.
rem The first start fetches the package manager uv into bin\ (install.ps1); uv fetches Python 3.12 by itself.
rem The program opens in its own window; closing that window stops it. This console must stay open meanwhile.
cd /d "%~dp0"
if not exist "bin\uv.exe" (
  powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1" -NoShortcut -NoStart
  if errorlevel 1 goto failed
)
"bin\uv.exe" run --no-project --python 3.12 start.py --app %*
if errorlevel 1 goto failed
goto :eof
:failed
echo.
echo DeepHoard could not start. Check the internet connection and try again.
pause
