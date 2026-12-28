# Cross-Platform Windows Build Script (PowerShell) — RestoreVideo Studio (WebView2 + CUDA/Vulkan)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

Write-Host "==> [1/4] Generating Windows .ico icon ..."
uv run python scripts/generate_icons.py

Write-Host "==> [2/4] Building React Studio UI ..."
Set-Location "$Root\desktop-ui"
npm.cmd install
npm.cmd run build

Write-Host "==> [3/4] Compiling native Windows x64 Desktop Shell (Edge WebView2) ..."
Set-Location "$Root\desktop-shell"
cargo build --release

Write-Host "==> [4/4] Staging Windows Distribution in dist\RestoreVideo ..."
$DistDir = "$Root\dist\RestoreVideo"
New-Item -ItemType Directory -Force -Path $DistDir | Out-Null
Copy-Item "$Root\desktop-shell\target\release\restorevideo-studio.exe" "$DistDir\RestoreVideo Studio.exe" -Force
Set-Content -Path "$DistDir\project_root.txt" -Value $Root

Write-Host "Done: $DistDir\RestoreVideo Studio.exe"
Write-Host "Place Windows CUDA/Vulkan sd-cli.exe and llama-mtmd-cli.exe into %LOCALAPPDATA%\RestoreVideo\bin or .\bin\"
