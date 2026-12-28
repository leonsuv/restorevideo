# Automatic Windows 11 + NVIDIA CUDA (RTX 3060 Ti 8GB+) Setup Script for RestoreVideo Studio
# Installs uv (if missing), syncs Python 3.12 venv (incl. bundled FFmpeg via imageio-ffmpeg),
# downloads official prebuilt CUDA 12 binaries for stable-diffusion.cpp (sd-cli.exe) and
# llama.cpp (llama-mtmd-cli.exe) into isolated .\bin\sd and .\bin\llama directories
# (preventing ggml.dll / cudart DLL collisions), and optionally builds the native WebView2 .exe.

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  RestoreVideo Studio — Windows CUDA 12 Auto-Setup" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

# 1. Ensure Astral uv is installed (automatically manages standalone Python 3.12 + dependencies)
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    $UvDefault = "$env:USERPROFILE\.local\bin\uv.exe"
    if (Test-Path $UvDefault) {
        $env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
    } else {
        Write-Host "==> [1/4] Installing uv package manager ..." -ForegroundColor Yellow
        irm https://astral.sh/uv/install.ps1 | iex
        $env:Path = "$env:USERPROFILE\.local\bin;$env:USERPROFILE\.cargo\bin;$env:Path"
    }
} else {
    Write-Host "==> [1/4] uv found: $((Get-Command uv).Source)" -ForegroundColor Green
}

# 2. Create Python 3.12 virtual environment & install Python packages
Write-Host "==> [2/4] Syncing Python 3.12 environment via uv ..." -ForegroundColor Yellow
if (-not (Test-Path "$Root\.venv")) {
    uv venv --python 3.12
}
uv sync --extra dev

# Helper: Download & extract a GitHub Release zip into a target folder (flattening single top-level subfolder if present)
function Install-ReleaseZip {
    param(
        [string]$DownloadUrl,
        [string]$DestDir,
        [string]$Label
    )
    New-Item -ItemType Directory -Force -Path $DestDir | Out-Null
    $TmpZip = Join-Path $env:TEMP ("restorevideo_" + [Guid]::NewGuid().ToString("N") + ".zip")
    $TmpExt = Join-Path $env:TEMP ("restorevideo_ext_" + [Guid]::NewGuid().ToString("N"))
    Write-Host "    Downloading $Label ..." -ForegroundColor Gray
    Invoke-WebRequest -Uri $DownloadUrl -OutFile $TmpZip -Headers @{ "User-Agent" = "RestoreVideoStudio-Setup" }
    Expand-Archive -Path $TmpZip -DestinationPath $TmpExt -Force

    Get-ChildItem -Path $TmpExt -Recurse -File | ForEach-Object {
        Copy-Item -Path $_.FullName -Destination (Join-Path $DestDir $_.Name) -Force
    }
    Remove-Item -Force $TmpZip -ErrorAction SilentlyContinue
    Remove-Item -Recurse -Force $TmpExt -ErrorAction SilentlyContinue
}

$Headers = @{ "User-Agent" = "RestoreVideoStudio-Setup" }

# 3. Download official leejet/stable-diffusion.cpp Windows CUDA 12 binary + cudart DLLs into .\bin\sd
$SdDir = "$Root\bin\sd"
if (-not (Test-Path "$SdDir\sd-cli.exe")) {
    Write-Host "==> [3/4] Downloading stable-diffusion.cpp (CUDA 12 x64) into .\bin\sd ..." -ForegroundColor Yellow
    $SdRel = Invoke-RestMethod -Uri "https://api.github.com/repos/leejet/stable-diffusion.cpp/releases/latest" -Headers $Headers
    $SdAsset = $SdRel.assets | Where-Object { $_.name -like "*bin-win-cuda12-x64.zip" } | Select-Object -First 1
    $SdCudaRt = $SdRel.assets | Where-Object { $_.name -like "cudart-sd-bin-win-cu12-x64.zip" } | Select-Object -First 1

    if (-not $SdAsset) {
        throw "Could not find *bin-win-cuda12-x64.zip in latest leejet/stable-diffusion.cpp release."
    }
    Install-ReleaseZip -DownloadUrl $SdAsset.browser_download_url -DestDir $SdDir -Label $SdAsset.name
    if ($SdCudaRt) {
        Install-ReleaseZip -DownloadUrl $SdCudaRt.browser_download_url -DestDir $SdDir -Label $SdCudaRt.name
    }
} else {
    Write-Host "==> [3/4] sd-cli.exe already installed in .\bin\sd" -ForegroundColor Green
}

# 4. Download official ggml-org/llama.cpp Windows CUDA 12.4 binary + cudart DLLs into .\bin\llama
$LlamaDir = "$Root\bin\llama"
if (-not (Test-Path "$LlamaDir\llama-mtmd-cli.exe")) {
    Write-Host "==> [4/4] Downloading llama.cpp (CUDA 12.4 x64) into .\bin\llama ..." -ForegroundColor Yellow
    $LlamaRels = Invoke-RestMethod -Uri "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=8" -Headers $Headers
    $PickedLlama = $null
    $PickedCudaRt = $null
    foreach ($rel in $LlamaRels) {
        $candBin = $rel.assets | Where-Object { $_.name -like "llama-*-bin-win-cuda-12.*-x64.zip" } | Select-Object -First 1
        $candRt = $rel.assets | Where-Object { $_.name -like "cudart-llama-*-bin-win-cuda-12.*-x64.zip" -or $_.name -like "cudart-llama-bin-win-cuda-12.*-x64.zip" } | Select-Object -First 1
        if ($candBin) {
            $PickedLlama = $candBin
            $PickedCudaRt = $candRt
            break
        }
    }
    if (-not $PickedLlama) {
        throw "Could not find llama-*-bin-win-cuda-12.*-x64.zip in recent ggml-org/llama.cpp releases."
    }
    Install-ReleaseZip -DownloadUrl $PickedLlama.browser_download_url -DestDir $LlamaDir -Label $PickedLlama.name
    if ($PickedCudaRt) {
        Install-ReleaseZip -DownloadUrl $PickedCudaRt.browser_download_url -DestDir $LlamaDir -Label $PickedCudaRt.name
    }
} else {
    Write-Host "==> [4/6] llama-mtmd-cli.exe already installed in .\bin\llama" -ForegroundColor Green
}

# 5. Download RealESRGAN-ncnn-vulkan (4x / 1440p / 4K GPU Batch Super-Resolution) into .\bin\realesrgan
$EsrDir = "$Root\bin\realesrgan"
if (-not (Test-Path "$EsrDir\realesrgan-ncnn-vulkan.exe")) {
    Write-Host "==> [5/6] Downloading realesrgan-ncnn-vulkan (4x GPU SR) into .\bin\realesrgan ..." -ForegroundColor Yellow
    New-Item -ItemType Directory -Force -Path $EsrDir | Out-Null
    $TmpEsr = Join-Path $env:TEMP "restorevideo_realesrgan.zip"
    $TmpEsrExt = Join-Path $env:TEMP "restorevideo_realesrgan_ext"
    Invoke-WebRequest -Uri "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesrgan-ncnn-vulkan-20220424-windows.zip" -OutFile $TmpEsr -Headers $Headers
    if (Test-Path $TmpEsrExt) { Remove-Item -Recurse -Force $TmpEsrExt }
    Expand-Archive -Path $TmpEsr -DestinationPath $TmpEsrExt -Force
    Copy-Item -Force "$TmpEsrExt\realesrgan-ncnn-vulkan.exe" "$EsrDir\"
    Copy-Item -Force "$TmpEsrExt\vcomp140*.dll" "$EsrDir\" -ErrorAction SilentlyContinue
    Copy-Item -Recurse -Force "$TmpEsrExt\models" "$EsrDir\"
    Remove-Item -Force $TmpEsr -ErrorAction SilentlyContinue
    Remove-Item -Recurse -Force $TmpEsrExt -ErrorAction SilentlyContinue
} else {
    Write-Host "==> [5/6] realesrgan-ncnn-vulkan.exe already installed in .\bin\realesrgan" -ForegroundColor Green
}

# 6. Download RIFE-ncnn-vulkan (RIFE v4.6 GPU Frame Generation 24-120fps) into .\bin\rife
$RifeDir = "$Root\bin\rife"
if (-not (Test-Path "$RifeDir\rife-ncnn-vulkan.exe")) {
    Write-Host "==> [6/6] Downloading rife-ncnn-vulkan (RIFE v4.6 GPU Frame Gen) into .\bin\rife ..." -ForegroundColor Yellow
    New-Item -ItemType Directory -Force -Path $RifeDir | Out-Null
    $TmpRife = Join-Path $env:TEMP "restorevideo_rife.zip"
    $TmpRifeExt = Join-Path $env:TEMP "restorevideo_rife_ext"
    Invoke-WebRequest -Uri "https://github.com/nihui/rife-ncnn-vulkan/releases/download/20221029/rife-ncnn-vulkan-20221029-windows.zip" -OutFile $TmpRife -Headers $Headers
    if (Test-Path $TmpRifeExt) { Remove-Item -Recurse -Force $TmpRifeExt }
    Expand-Archive -Path $TmpRife -DestinationPath $TmpRifeExt -Force
    $RifeInner = Get-ChildItem -Directory $TmpRifeExt | Select-Object -First 1
    Copy-Item -Force (Join-Path $RifeInner.FullName "rife-ncnn-vulkan.exe") "$RifeDir\"
    Copy-Item -Force (Join-Path $RifeInner.FullName "vcomp140*.dll") "$RifeDir\" -ErrorAction SilentlyContinue
    Copy-Item -Recurse -Force (Join-Path $RifeInner.FullName "rife-v4.6") "$RifeDir\"
    Remove-Item -Force $TmpRife -ErrorAction SilentlyContinue
    Remove-Item -Recurse -Force $TmpRifeExt -ErrorAction SilentlyContinue
} else {
    Write-Host "==> [6/6] rife-ncnn-vulkan.exe already installed in .\bin\rife" -ForegroundColor Green
}

Write-Host "`n==> Verifying GPU detection via sd-cli.exe --list-devices:" -ForegroundColor Cyan
& "$SdDir\sd-cli.exe" --list-devices

Write-Host "`n==> Verifying bundled FFmpeg:" -ForegroundColor Cyan
uv run python -c "import imageio_ffmpeg; print('FFmpeg:', imageio_ffmpeg.get_ffmpeg_exe())"

# Optional: Build native Rust WebView2 .exe if Cargo is installed on this Windows machine
if (Get-Command cargo -ErrorAction SilentlyContinue) {
    Write-Host "`n==> Rust/Cargo detected! Building optional native WebView2 executable ..." -ForegroundColor Cyan
    Push-Location "$Root\desktop-shell"
    try {
        cargo build --release
        $DistDir = "$Root\dist\RestoreVideo"
        New-Item -ItemType Directory -Force -Path $DistDir | Out-Null
        Copy-Item "$Root\desktop-shell\target\release\restorevideo-studio.exe" "$DistDir\RestoreVideo Studio.exe" -Force
        Set-Content -Path "$DistDir\project_root.txt" -Value $Root
        Write-Host "    Native app built: $DistDir\RestoreVideo Studio.exe" -ForegroundColor Green
    } catch {
        Write-Host "    Skipping optional Rust shell build (Edge App-Window launcher will be used)." -ForegroundColor Yellow
    } finally {
        Pop-Location
    }
}

Write-Host "`n✓ Setup complete! Double-click run_windows.bat to open RestoreVideo Studio." -ForegroundColor Green
