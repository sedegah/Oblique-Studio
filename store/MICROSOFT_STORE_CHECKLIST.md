# Oblique - Microsoft Store Deployment Checklist

## 1. Store Sandbox Readiness (Already Implemented)
- **Writable Data Path**: When packaged under `WindowsApps` (or `OBLIQUE_STORE_MODE=1`), `app/config.py` and `src/oblique_desktop.py` automatically redirect all writable logs, presets, Library catalog, Frame Select cache, and Oblique Flow workflows to `%LOCALAPPDATA%\Oblique\data\`.
- **Exports**: Saved photos and extracted video frames write cleanly to `%USERPROFILE%\Pictures\Oblique\`.
- **Zero Telemetry / 100% Offline**: All AI models (Real-ESRGAN, CodeFormer, YuNet, U2-Net) run locally with no outbound network calls.

## 2. Reserve App Identity in Partner Center
1. Open **Microsoft Partner Center -> Apps and games -> New product -> Reserve "Oblique"**.
2. Copy your assigned **Package/Identity/Name** and **Package/Identity/Publisher** (`CN=...`) from *Product identity*.
3. Update `store/AppxManifest.xml` (or pass `-Publisher "CN=..."` to `scripts/build_msix.ps1`).

## 3. Build the MSIX Package
1. Install the Windows 10/11 SDK (for `makeappx.exe` and WACK):
   ```powershell
   winget install Microsoft.WindowsSDK.10.0.22621
   ```
2. Build the standalone app bundle (`dist\Oblique`), then package the MSIX:
   ```powershell
   .\scripts\build_oblique.ps1
   .\scripts\build_msix.ps1 -Version "1.1.0.0" -Publisher "CN=YOUR-PARTNER-CENTER-ID"
   ```
   (For local sideload testing before Store upload, add `-SelfSign`.)

## 4. Verify & Submit
- Run **Windows App Certification Kit (WACK)** against `dist\Oblique_1.1.0.0_x64.msix`.
- Note in Partner Center **System Requirements**: `Windows 10 (19041+) / Windows 11 (64-bit), 8 GB RAM recommended, GPU with 2+ GB VRAM`.
- Upload the unsigned `.msix` directly to Partner Center (Microsoft signs Store packages automatically upon certification).
