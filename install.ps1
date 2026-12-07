# DeepHoard installer for Windows. Nothing has to be installed beforehand (no Python, no git).
#
#   irm https://raw.githubusercontent.com/DenisGradov/DeepHoard/main/install.ps1 | iex
#
# What it does: downloads the program into %LOCALAPPDATA%\DeepHoard, puts the package manager uv beside it
# (bin\uv.exe; uv fetches Python 3.12 by itself), makes a "DeepHoard" shortcut on the desktop and in the Start menu
# and starts the program. The program's own first-run page downloads the rest (about 6 GB).
# Run again to update: the code is replaced, the downloaded environments, models and your searches are kept.
# Started from inside a copy of the repository (start.bat does that), it only fetches uv into that copy.
# Messages are in English on purpose: Windows PowerShell 5.1 garbles non-ASCII text in a script without a BOM.
param(
    [string]$Dir = "",          # where to install (default %LOCALAPPDATA%\DeepHoard)
    [string]$Source = "",       # a zip of the repository (path or URL) instead of the main branch on GitHub
    [switch]$NoShortcut,
    [switch]$NoStart
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
$Repo = 'DenisGradov/DeepHoard'
# uv, pinned: its version and the sha256 of each archive (from the .sha256 files of that release; docs/developers.md)
$UvVersion = '0.13.13'
$UvSha256 = @{ 'x86_64' = 'b656d0fee47bfac6d2656743c74131b248aaadcfa7359fa0b0c05b07d8ed576a'; 'aarch64' = 'c01879cbb34ff21add63abe9a3ff44ce164eebf630b559b9a0fc3776604a86b9' }

function New-TempDir {
    $d = Join-Path ([IO.Path]::GetTempPath()) ('deephoard_' + [guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory $d | Out-Null
    return $d
}

$here = if ($PSScriptRoot) { $PSScriptRoot } else { '' }
$inPlace = $here -and (Test-Path (Join-Path $here 'start.py')) -and -not $Dir -and -not $Source
if ($inPlace) {
    $root = $here
} else {
    $root = if ($Dir) { $Dir } else { Join-Path $env:LOCALAPPDATA 'DeepHoard' }
    New-Item -ItemType Directory -Force $root | Out-Null
    $tmp = New-TempDir
    $zip = Join-Path $tmp 'src.zip'
    if ($Source -and (Test-Path $Source)) {
        Copy-Item $Source $zip
    } else {
        $url = if ($Source) { $Source } else { "https://github.com/$Repo/archive/refs/heads/main.zip" }
        Write-Host "DeepHoard: downloading the program..."
        Invoke-WebRequest -UseBasicParsing $url -OutFile $zip
    }
    Expand-Archive $zip -DestinationPath $tmp -Force
    $src = Get-ChildItem $tmp -Directory | Where-Object { Test-Path (Join-Path $_.FullName 'start.py') } | Select-Object -First 1
    if (-not $src) { throw 'the archive does not hold DeepHoard (no start.py)' }
    Copy-Item (Join-Path $src.FullName '*') $root -Recurse -Force
    Remove-Item $tmp -Recurse -Force
}

$bin = Join-Path $root 'bin'
$uv = Join-Path $bin 'uv.exe'
if (-not (Test-Path $uv)) {
    $arch = if ($env:PROCESSOR_ARCHITECTURE -eq 'ARM64') { 'aarch64' } else { 'x86_64' }
    Write-Host "DeepHoard: downloading the package manager (uv)..."
    $tmp = New-TempDir
    $zip = Join-Path $tmp 'uv.zip'
    Invoke-WebRequest -UseBasicParsing "https://github.com/astral-sh/uv/releases/download/$UvVersion/uv-$arch-pc-windows-msvc.zip" -OutFile $zip
    if ((Get-FileHash $zip -Algorithm SHA256).Hash.ToLower() -ne $UvSha256[$arch]) {
        Remove-Item $tmp -Recurse -Force
        throw "the downloaded uv $UvVersion does not match its checksum; not installing it. Try again later."
    }
    Expand-Archive $zip -DestinationPath $tmp -Force
    $exe = Get-ChildItem $tmp -Recurse -Filter 'uv.exe' | Select-Object -First 1
    if (-not $exe) { throw 'uv.exe is not in the downloaded archive' }
    New-Item -ItemType Directory -Force $bin | Out-Null
    Copy-Item $exe.FullName $uv -Force
    Remove-Item $tmp -Recurse -Force
}

$launcher = Join-Path $root 'start.bat'
if (-not $NoShortcut) {
    $shell = New-Object -ComObject WScript.Shell
    foreach ($place in @([Environment]::GetFolderPath('Desktop'), [Environment]::GetFolderPath('Programs'))) {
        if (-not $place) { continue }
        $lnk = $shell.CreateShortcut((Join-Path $place 'DeepHoard.lnk'))
        $lnk.TargetPath = $launcher
        $lnk.WorkingDirectory = $root
        $ico = Join-Path $root 'deephoard\icon.ico'
        if (Test-Path $ico) { $lnk.IconLocation = $ico }
        $lnk.WindowStyle = 7          # minimized: the console stays out of the way
        $lnk.Description = 'DeepHoard: surname search in scanned parish registers'
        $lnk.Save()
    }
    New-Item -ItemType Directory -Force $bin | Out-Null
    Set-Content -Path (Join-Path $bin '.shortcut') -Value 'made' -Encoding ASCII
    Write-Host "DeepHoard: shortcut 'DeepHoard' is on the desktop and in the Start menu."
}
Write-Host "DeepHoard is in $root"
if (-not $NoStart) {
    Write-Host "DeepHoard: starting..."
    Start-Process -FilePath $launcher -WorkingDirectory $root -WindowStyle Minimized
}
