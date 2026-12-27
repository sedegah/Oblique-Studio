param(
    [switch]$SkipVenvSetup,
    [switch]$SkipInstaller
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $Root

$CudaVenv = Join-Path $Root ".venv"
if (-not (Test-Path "$CudaVenv\Scripts\python.exe")) {
    throw "PyTorch CUDA virtual environment not found at $CudaVenv"
}

if (-not $SkipVenvSetup) {
    Write-Host "[1/4] Ensuring pyinstaller and pywebview in .venv (PyTorch CUDA)..." -ForegroundColor Cyan
    & "$CudaVenv\Scripts\python.exe" -m pip install pyinstaller pywebview
}

$CudaDistRoot = Join-Path $Root "dist\cuda"
$DistDir = Join-Path $CudaDistRoot "Oblique"
if (Test-Path $CudaDistRoot) {
    Remove-Item -Recurse -Force $CudaDistRoot
}

Write-Host "[2/4] Compiling dist\cuda\Oblique\Oblique.exe (PyTorch + CUDA)..." -ForegroundColor Cyan
& "$CudaVenv\Scripts\python.exe" -m PyInstaller `
    --noconfirm `
    --clean `
    --windowed `
    --onedir `
    --name "Oblique" `
    --distpath $CudaDistRoot `
    --icon "web\brand\oblique.ico" `
    --exclude-module scipy `
    --exclude-module matplotlib `
    --exclude-module tkinter `
    --exclude-module pytest `
    --exclude-module onnxruntime `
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
    throw "PyInstaller CUDA build failed with exit code $LASTEXITCODE"
}

Write-Host "[3/4] Copying web assets and PyTorch CUDA weights..." -ForegroundColor Cyan
Copy-Item -Recurse -Force "web" (Join-Path $DistDir "web")
New-Item -ItemType Directory -Force -Path (Join-Path $DistDir "weights") | Out-Null

foreach ($w in @("codeformer.pth", "realesr-general-x4v3.pth", "realesr-general-wdn-x4v3.pth", "face_detection_yunet_2023mar.onnx", "u2netp.onnx", "oblique_best.pt")) {
    $src = Join-Path $Root "weights\$w"
    if (Test-Path $src) {
        Copy-Item -Force $src (Join-Path $DistDir "weights\$w")
    }
}

$BuildDir = Join-Path $Root "build"
if (Test-Path $BuildDir) { Remove-Item -Recurse -Force $BuildDir }
$SpecFile = Join-Path $Root "Oblique.spec"
if (Test-Path $SpecFile) { Remove-Item -Force $SpecFile }

$TotalMB = [math]::Round(((Get-ChildItem $DistDir -Recurse -File | Measure-Object Length -Sum).Sum / 1MB), 1)
Write-Host ""
Write-Host "CUDA build complete: $DistDir\Oblique.exe ($TotalMB MB total)" -ForegroundColor Green

if (-not $SkipInstaller) {
    $IssPath = Join-Path $Root "installer\Oblique-CUDA.iss"
    $Iscc = @(
        (Get-Command iscc -ErrorAction SilentlyContinue).Source,
        "C:\Program Files (x86)\Inno Setup 6\ISCC.exe",
        "C:\Program Files\Inno Setup 6\ISCC.exe",
        "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe"
    ) | Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1

    if ((Test-Path $IssPath) -and $Iscc) {
        Write-Host "[4/4] Building Windows CUDA Installation Wizard (dist\ObliqueSetup-CUDA.exe)..." -ForegroundColor Cyan
        & $Iscc $IssPath
        if ($LASTEXITCODE -ne 0) {
            throw "Inno Setup compiler failed with exit code $LASTEXITCODE"
        }
        $SetupExe = Join-Path $Root "dist\ObliqueSetup-CUDA.exe"
        if (Test-Path $SetupExe) {
            $Slices = Get-ChildItem (Join-Path $Root "dist") -Filter "ObliqueSetup-CUDA*" -File
            $SetupMB = [math]::Round((($Slices | Measure-Object Length -Sum).Sum / 1MB), 1)
            Write-Host "CUDA Installer ready: $SetupExe ($SetupMB MB across $($Slices.Count) file(s))" -ForegroundColor Green
        }
    } else {
        Write-Host "Skipping installer build (Inno Setup 6 not found)." -ForegroundColor Yellow
    }
}
