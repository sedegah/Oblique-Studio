param(
    [switch]$SkipVenvSetup,
    [switch]$SkipInstaller
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $Root

$BuildVenv = Join-Path $Root ".venv-build"
if (-not $SkipVenvSetup) {
    if (-not (Test-Path $BuildVenv)) {
        Write-Host "[1/4] Creating clean lightweight build venv (.venv-build)..." -ForegroundColor Cyan
        python -m venv $BuildVenv
    }
    Write-Host "[2/4] Installing lightweight Full-AI runtime (onnxruntime-directml + pywebview + pyinstaller)..." -ForegroundColor Cyan
    & "$BuildVenv\Scripts\python.exe" -m pip install --upgrade pip
    & "$BuildVenv\Scripts\python.exe" -m pip install `
        pyinstaller pywebview onnxruntime-directml `
        fastapi uvicorn python-multipart pillow pillow-heif opencv-python-headless numpy rawpy
}

Write-Host "[3/4] Compiling dist\Oblique\Oblique.exe (--onedir)..." -ForegroundColor Cyan
& "$BuildVenv\Scripts\python.exe" -m PyInstaller `
    --noconfirm `
    --clean `
    --windowed `
    --onedir `
    --name "Oblique" `
    --icon "web\brand\oblique.ico" `
    --exclude-module torch `
    --exclude-module torchvision `
    --exclude-module torchaudio `
    --exclude-module scipy `
    --exclude-module matplotlib `
    --exclude-module tkinter `
    --exclude-module pytest `
    --hidden-import uvicorn.logging `
    --hidden-import uvicorn.loops.auto `
    --hidden-import uvicorn.protocols.http.auto `
    --hidden-import uvicorn.protocols.http.h11_impl `
    --hidden-import h11 `
    --hidden-import uvicorn.lifespan.on `
    --paths "$Root" `
    --paths "$Root\src" `
    "src\oblique_desktop.py"
if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller build failed with exit code $LASTEXITCODE"
}

Write-Host "[4/4] Copying web assets and ONNX weights next to Oblique.exe..." -ForegroundColor Cyan
$DistDir = Join-Path $Root "dist\Oblique"
Copy-Item -Recurse -Force "web" (Join-Path $DistDir "web")
New-Item -ItemType Directory -Force -Path (Join-Path $DistDir "weights") | Out-Null

Get-ChildItem "weights\*.onnx*" -ErrorAction SilentlyContinue | ForEach-Object {
    Copy-Item -Force $_.FullName (Join-Path $DistDir "weights\$($_.Name)")
}

$TotalMB = [math]::Round(((Get-ChildItem $DistDir -Recurse -File | Measure-Object Length -Sum).Sum / 1MB), 1)

$BuildDir = Join-Path $Root "build"
if (Test-Path $BuildDir) {
    Remove-Item -Recurse -Force $BuildDir
}

Write-Host ""
Write-Host "Build complete: $DistDir\Oblique.exe ($TotalMB MB total)" -ForegroundColor Green

if (-not $SkipInstaller) {
    $IssPath = Join-Path $Root "installer\Oblique.iss"
    $Iscc = @(
        (Get-Command iscc -ErrorAction SilentlyContinue).Source,
        "C:\Program Files (x86)\Inno Setup 6\ISCC.exe",
        "C:\Program Files\Inno Setup 6\ISCC.exe",
        "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe"
    ) | Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1

    if ((Test-Path $IssPath) -and $Iscc) {
        Write-Host "[5/5] Building Windows installer (dist\ObliqueSetup.exe)..." -ForegroundColor Cyan
        & $Iscc $IssPath
        if ($LASTEXITCODE -ne 0) {
            throw "Inno Setup compiler failed with exit code $LASTEXITCODE"
        }
        $SetupExe = Join-Path $Root "dist\ObliqueSetup.exe"
        if (Test-Path $SetupExe) {
            $SetupMB = [math]::Round(((Get-Item $SetupExe).Length / 1MB), 1)
            Write-Host "Installer ready: $SetupExe ($SetupMB MB)" -ForegroundColor Green
        }
    } else {
        Write-Host "Skipping installer build (Inno Setup 6 not found). Install with: winget install JRSoftware.InnoSetup" -ForegroundColor Yellow
    }
}
