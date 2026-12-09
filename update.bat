@echo off
rem DeepHoard: update by hand (Windows). Double-click this file.
rem For a copy that has no Update button yet (version 2.0), or when that button does not work.
rem It finds the DeepHoard folder (this file's own folder, else the one the DeepHoard shortcut points to, else
rem %LOCALAPPDATA%\DeepHoard), downloads the current program from GitHub and lays it over that folder with the
rem program's own installer (install.ps1). Books, finds, models and settings are not touched.
rem Settings (environment): DEEPHOARD_SOURCE (a zip of the repository, path or URL), DEEPHOARD_NO_START=1.
rem Messages are in English on purpose: the Windows console garbles other alphabets in a batch file.
setlocal
set "DH="
if exist "%~dp0start.py" set "DH=%~dp0."
if not defined DH for /f "usebackq delims=" %%i in (`powershell -NoProfile -Command "$s = New-Object -ComObject WScript.Shell; foreach ($p in [Environment]::GetFolderPath('Desktop'), [Environment]::GetFolderPath('Programs')) { $l = Join-Path $p 'DeepHoard.lnk'; if (Test-Path $l) { $d = Split-Path $s.CreateShortcut($l).TargetPath; if ($d -and (Test-Path (Join-Path $d 'start.py'))) { $d; break } } }"`) do set "DH=%%i"
if not defined DH if exist "%LOCALAPPDATA%\DeepHoard\start.py" set "DH=%LOCALAPPDATA%\DeepHoard"
if not defined DH (
  echo DeepHoard was not found on this computer.
  echo Put this file into the DeepHoard folder ^(the one with start.bat^) and double-click it again.
  pause
  exit /b 1
)
echo DeepHoard is in: %DH%
echo It will be updated to the current version. Your books, finds and models stay.
echo.
rem one line from here on: this file itself may be replaced by the update while it runs
powershell -NoProfile -ExecutionPolicy Bypass -Command "$ErrorActionPreference = 'Stop'; $ProgressPreference = 'SilentlyContinue'; [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12; $d = (Resolve-Path $env:DH).Path; $port = '8770'; try { $port = (Get-Content (Join-Path $d 'output\app\port') -ErrorAction Stop | Select-Object -First 1).Trim() } catch {}; while ($true) { try { Invoke-WebRequest -UseBasicParsing ('http://127.0.0.1:' + $port + '/api/ping') -TimeoutSec 2 | Out-Null } catch { break }; Read-Host 'DeepHoard is open. Close it (Settings - Quit the program), then press Enter' | Out-Null }; $f = Join-Path ([IO.Path]::GetTempPath()) 'deephoard_install.ps1'; Write-Host 'DeepHoard: downloading the installer...'; Invoke-WebRequest -UseBasicParsing 'https://raw.githubusercontent.com/DenisGradov/DeepHoard/main/install.ps1' -OutFile $f; $a = @{ Dir = $d; NoShortcut = $true }; if ($env:DEEPHOARD_SOURCE) { $a.Source = $env:DEEPHOARD_SOURCE }; if ($env:DEEPHOARD_NO_START) { $a.NoStart = $true }; & $f @a; Remove-Item $f -ErrorAction SilentlyContinue; Write-Host 'DeepHoard is updated.'" && (echo. & pause & exit /b 0) || (echo. & echo The update did not work. Check the internet connection and try again. & pause & exit /b 1)
