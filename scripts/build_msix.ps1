param(
    [string]$Version = "1.2.0.0",
    [string]$Publisher = "",
    [switch]$SelfSign,
    [string]$OutPath = ""
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$DistApp = Join-Path $Root "dist\Oblique"
$StoreDir = Join-Path $Root "store"
$StageDir = Join-Path $Root "dist\msix_stage"
$OutMsix = if ($OutPath) { $OutPath } else { Join-Path $Root "dist\Oblique_${Version}_x64.msix" }

if (-not (Test-Path (Join-Path $DistApp "Oblique.exe"))) {
    throw "dist\Oblique\Oblique.exe not found. Run scripts\build_oblique.ps1 first."
}
if (-not (Test-Path (Join-Path $DistApp "ObliqueEngine.exe"))) {
    throw "dist\Oblique\ObliqueEngine.exe not found. Run scripts\build_oblique.ps1 first."
}

$MakeAppx = Get-ChildItem "C:\Program Files (x86)\Windows Kits\10\bin" -Recurse -Filter "makeappx.exe" -ErrorAction SilentlyContinue |
    Where-Object { $_.FullName -match "\\x64\\" } |
    Sort-Object FullName -Descending |
    Select-Object -First 1

if (-not $MakeAppx) {
    throw "Windows SDK makeappx.exe not found. Install it with: winget install Microsoft.WindowsSDK.10.0.22621"
}

if (Test-Path $StageDir) { Remove-Item $StageDir -Recurse -Force }
New-Item -ItemType Directory -Path $StageDir -Force | Out-Null

Copy-Item -Path (Join-Path $DistApp "*") -Destination $StageDir -Recurse -Force

$StageAssets = Join-Path $StageDir "Assets"
New-Item -ItemType Directory -Path $StageAssets -Force | Out-Null
Get-ChildItem (Join-Path $StoreDir "Assets") -File | Where-Object {
    $_.Name -notmatch "^StorePoster-" -and $_.Name -notmatch "^StoreLogo-\d+x\d+\.png$"
} | ForEach-Object {
    Copy-Item -Path $_.FullName -Destination (Join-Path $StageAssets $_.Name) -Force
}

$ManifestText = Get-Content (Join-Path $StoreDir "AppxManifest.xml") -Raw
$ManifestText = $ManifestText -creplace '(?<!Min)\bVersion="[^"]+"', "Version=`"$Version`""
if ($Publisher) {
    $ManifestText = $ManifestText -creplace '\bPublisher="[^"]+"', "Publisher=`"$Publisher`""
}
Set-Content -Path (Join-Path $StageDir "AppxManifest.xml") -Value $ManifestText -Encoding UTF8

if (Test-Path $OutMsix) { Remove-Item $OutMsix -Force }
& $MakeAppx.FullName pack /d $StageDir /p $OutMsix /o
if ($LASTEXITCODE -ne 0) {
    throw "makeappx.exe failed with exit code $LASTEXITCODE"
}

if ($SelfSign) {
    $EffectivePublisher = $Publisher
    if (-not $EffectivePublisher -and ($ManifestText -match 'Publisher="([^"]+)"')) {
        $EffectivePublisher = $Matches[1]
    }
    $SignTool = Get-ChildItem "C:\Program Files (x86)\Windows Kits\10\bin" -Recurse -Filter "signtool.exe" -ErrorAction SilentlyContinue |
        Where-Object { $_.FullName -match "\\x64\\" } |
        Sort-Object FullName -Descending |
        Select-Object -First 1
    $Cert = Get-ChildItem Cert:\CurrentUser\My | Where-Object { $_.Subject -eq $EffectivePublisher } | Select-Object -First 1
    if (-not $Cert) {
        $Cert = New-SelfSignedCertificate -Type Custom -Subject $EffectivePublisher -KeyUsage DigitalSignature -FriendlyName "Oblique MSIX Dev" -CertStoreLocation "Cert:\CurrentUser\My" -TextExtension @("2.5.29.37={text}1.3.6.1.5.5.7.3.3", "2.5.29.19={text}")
    }
    if ($SignTool) {
        & $SignTool.FullName sign /fd SHA256 /sha1 $Cert.Thumbprint $OutMsix
        if ($LASTEXITCODE -ne 0) {
            throw "signtool.exe failed with exit code $LASTEXITCODE"
        }
    }
}

Remove-Item $StageDir -Recurse -Force
Write-Host "Built Microsoft Store MSIX package: $OutMsix"
