$ErrorActionPreference = "Stop"

$prefsKey = "HKCU:\Software\Microsoft\DirectX\UserGpuPreferences"
if (-not (Test-Path $prefsKey)) { New-Item -Path $prefsKey -Force | Out-Null }

$candidates = @()

foreach ($base in @("$env:LOCALAPPDATA\Programs\Python", "C:\Python*")) {
    foreach ($dir in (Get-ChildItem -Path $base -Directory -ErrorAction SilentlyContinue)) {
        foreach ($name in @("python.exe", "pythonw.exe")) {
            $exe = Join-Path $dir.FullName $name
            if (Test-Path $exe) { $candidates += $exe }
        }
    }
}
$pyLauncher = "$env:LOCALAPPDATA\Programs\Python\Launcher\py.exe"
if (Test-Path $pyLauncher) { $candidates += $pyLauncher }

$project = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
foreach ($rel in @(
    ".venv\Scripts\python.exe", ".venv\Scripts\pythonw.exe",
    ".venv-build\Scripts\python.exe", "dist\Oblique\Oblique.exe"
)) {
    $exe = Join-Path $project $rel
    if (Test-Path $exe) { $candidates += $exe }
}

foreach ($root in @("$env:USERPROFILE\Documents", "$env:USERPROFILE\Desktop", "$env:USERPROFILE\source")) {
    if (-not (Test-Path $root)) { continue }
    Get-ChildItem -LiteralPath $root -Filter "python.exe" -File -Recurse -Depth 6 -Force -ErrorAction SilentlyContinue |
        Where-Object { $_.FullName -match '\\(Scripts|bin)\\python\.exe$' } |
        ForEach-Object {
            $candidates += $_.FullName
            $pythonw = Join-Path $_.DirectoryName "pythonw.exe"
            if (Test-Path $pythonw) { $candidates += $pythonw }
        }
}

$dockerRoots = @(
    "$env:LOCALAPPDATA\Programs\DockerDesktop",
    "C:\Program Files\Docker\Docker"
)
foreach ($root in $dockerRoots) {
    if (-not (Test-Path $root)) { continue }
    foreach ($rel in @(
        "Docker Desktop.exe", "frontend\Docker Desktop.exe", "resources\Docker desktop.exe",
        "resources\com.docker.backend.exe", "resources\com.docker.admin.exe",
        "resources\com.docker.build.exe", "resources\dockerd.exe",
        "resources\bin\docker.exe", "resources\bin\docker-compose.exe",
        "resources\model-runner\bin\com.docker.llama-server.exe",
        "resources\model-runner\bin\com.docker.nv-gpu-info.exe"
    )) {
        $exe = Join-Path $root $rel
        if (Test-Path $exe) { $candidates += $exe }
    }
}

foreach ($exe in @("$env:WINDIR\System32\wsl.exe", "$env:WINDIR\System32\wslhost.exe", "$env:WINDIR\System32\wslservice.exe")) {
    if (Test-Path $exe) { $candidates += $exe }
}

$candidates = $candidates | Sort-Object -Unique
foreach ($exe in $candidates) {
    New-ItemProperty -Path $prefsKey -Name $exe -Value "GpuPreference=2;" -PropertyType String -Force | Out-Null
}

[Environment]::SetEnvironmentVariable("CUDA_VISIBLE_DEVICES", "0", "User")
[Environment]::SetEnvironmentVariable("CUDA_DEVICE_ORDER", "PCI_BUS_ID", "User")
[Environment]::SetEnvironmentVariable("NVIDIA_VISIBLE_DEVICES", "all", "User")
[Environment]::SetEnvironmentVariable("NVIDIA_DRIVER_CAPABILITIES", "compute,utility", "User")

Write-Host "High-performance GPU preference pinned for $($candidates.Count) executables:" -ForegroundColor Green
$candidates | ForEach-Object { Write-Host "  $_" }
Write-Host "CUDA_VISIBLE_DEVICES=0  CUDA_DEVICE_ORDER=PCI_BUS_ID  (User scope)" -ForegroundColor Green
Write-Host "NVIDIA_VISIBLE_DEVICES=all  NVIDIA_DRIVER_CAPABILITIES=compute,utility  (User scope)" -ForegroundColor Green

Add-Type -ErrorAction SilentlyContinue @"
using System;
using System.Runtime.InteropServices;
public static class EnvBroadcast {
    [DllImport("user32.dll", SetLastError = true, CharSet = CharSet.Unicode)]
    public static extern IntPtr SendMessageTimeout(
        IntPtr hWnd, uint Msg, UIntPtr wParam, string lParam,
        uint fuFlags, uint uTimeout, out UIntPtr lpdwResult);
}
"@
$result = [UIntPtr]::Zero
[void][EnvBroadcast]::SendMessageTimeout([IntPtr]0xffff, 0x001A, [UIntPtr]::Zero, "Environment", 2, 5000, [ref]$result)
Write-Host "Environment change broadcast sent. Restart already-open terminals/apps to inherit it."
