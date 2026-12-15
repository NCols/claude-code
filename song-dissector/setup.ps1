<#
  Song Dissector - one-command setup for native Windows 10/11.

  Everything is installed INSIDE this folder (nothing system-wide, nothing in your user profile):
    tools\uv\          uv (Python/package manager, single exe)
    tools\python\      Python 3.12 (managed by uv)
    tools\uv-cache\    package download cache
    tools\ffmpeg\      ffmpeg + ffprobe (static build)
    .venv\             virtual environment with all Python packages (PyTorch with CUDA if an NVIDIA GPU is found)
    models\            ML weights (Demucs, Beat This!, LarsNet); torchcrepe/Basic Pitch weights ship inside their packages
    third_party\       LarsNet source (downloaded, not redistributed)

  Usage (from this folder):   powershell -ExecutionPolicy Bypass -File setup.ps1
  Options:  -Cpu         force CPU-only PyTorch
            -SkipModels  don't download model weights now
            -Reinstall   delete .venv and reinstall packages
#>
param([switch]$Cpu, [switch]$SkipModels, [switch]$Reinstall)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"   # makes Invoke-WebRequest much faster
$App = $PSScriptRoot
$Tools = Join-Path $App "tools"
New-Item -ItemType Directory -Force -Path $Tools | Out-Null

function Step($msg) { Write-Host "`n==> $msg" -ForegroundColor Cyan }
function Fail($msg) { Write-Host "ERROR: $msg" -ForegroundColor Red; exit 1 }

# Keep every cache inside the app folder
$env:UV_PYTHON_INSTALL_DIR = Join-Path $Tools "python"
$env:UV_CACHE_DIR = Join-Path $Tools "uv-cache"
$env:UV_PYTHON_PREFERENCE = "only-managed"
$env:UV_LINK_MODE = "copy"
$env:TORCH_HOME = Join-Path $App "models\torch"
$env:PIP_DISABLE_PIP_VERSION_CHECK = "1"

# ---------------------------------------------------------------- 1. uv
$Uv = Join-Path $Tools "uv\uv.exe"
if (-not (Test-Path $Uv)) {
    Step "Downloading uv (Python manager) into tools\uv"
    $zip = Join-Path $Tools "uv.zip"
    Invoke-WebRequest "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip" -OutFile $zip
    Expand-Archive $zip -DestinationPath (Join-Path $Tools "uv") -Force
    Remove-Item $zip
    if (-not (Test-Path $Uv)) {
        $found = Get-ChildItem (Join-Path $Tools "uv") -Recurse -Filter uv.exe | Select-Object -First 1
        if ($found) { Move-Item $found.FullName $Uv -Force } else { Fail "uv.exe not found after download" }
    }
}
Write-Host "uv: $(& $Uv --version)"

# ---------------------------------------------------------------- 2. Python 3.12 + venv
Step "Installing Python 3.12 into tools\python"
& $Uv python install 3.12
if ($LASTEXITCODE -ne 0) { Fail "uv python install failed" }

$Venv = Join-Path $App ".venv"
if ($Reinstall -and (Test-Path $Venv)) { Remove-Item -Recurse -Force $Venv }
if (-not (Test-Path (Join-Path $Venv "Scripts\python.exe"))) {
    Step "Creating virtual environment .venv"
    & $Uv venv $Venv --python 3.12
    if ($LASTEXITCODE -ne 0) { Fail "venv creation failed" }
}
$Py = Join-Path $Venv "Scripts\python.exe"

# ---------------------------------------------------------------- 3. ffmpeg (portable)
$Ff = Join-Path $Tools "ffmpeg\bin\ffmpeg.exe"
if (-not (Test-Path $Ff)) {
    Step "Downloading ffmpeg (static build) into tools\ffmpeg"
    try {
        $zip = Join-Path $Tools "ffmpeg.zip"
        Invoke-WebRequest "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-gpl.zip" -OutFile $zip
        $tmp = Join-Path $Tools "ffmpeg-tmp"
        Expand-Archive $zip -DestinationPath $tmp -Force
        $inner = Get-ChildItem $tmp -Directory | Select-Object -First 1
        if (Test-Path (Join-Path $Tools "ffmpeg")) { Remove-Item -Recurse -Force (Join-Path $Tools "ffmpeg") }
        Move-Item $inner.FullName (Join-Path $Tools "ffmpeg")
        Remove-Item -Recurse -Force $tmp; Remove-Item $zip
    } catch {
        Write-Host "Portable ffmpeg download failed ($_). Falling back to winget (installs to your user profile)." -ForegroundColor Yellow
        winget install --id Gyan.FFmpeg -e --accept-source-agreements --accept-package-agreements
    }
}

# ---------------------------------------------------------------- 4. PyTorch (CUDA if NVIDIA GPU)
$HasNvidia = $false
if (-not $Cpu) {
    try { & nvidia-smi -L 2>$null | Out-Null; if ($LASTEXITCODE -eq 0) { $HasNvidia = $true } } catch {}
}
$torchOk = $false
try { & $Py -c "import torch, torchaudio" 2>$null; if ($LASTEXITCODE -eq 0) { $torchOk = $true } } catch {}
if (-not $torchOk) {
    if ($HasNvidia) {
        Step "NVIDIA GPU found: installing CUDA PyTorch"
        foreach ($cu in @("cu130", "cu129", "cu128", "cu126", "cu124")) {
            & $Uv pip install --python $Py torch torchaudio --index-url "https://download.pytorch.org/whl/$cu"
            if ($LASTEXITCODE -eq 0) { Write-Host "Installed PyTorch from $cu"; $torchOk = $true; break }
        }
    }
    if (-not $torchOk) {
        Step "Installing CPU PyTorch"
        & $Uv pip install --python $Py torch torchaudio --index-url "https://download.pytorch.org/whl/cpu"
        if ($LASTEXITCODE -ne 0) { Fail "PyTorch install failed" }
    }
}

# ---------------------------------------------------------------- 5. Python packages
Step "Installing Python packages"
& $Uv pip install --python $Py -r (Join-Path $App "requirements.txt")
if ($LASTEXITCODE -ne 0) { Fail "package install failed" }
# Basic Pitch without TensorFlow: we run its bundled ONNX model with onnxruntime.
& $Uv pip install --python $Py --no-deps "basic-pitch==0.4.0"
if ($LASTEXITCODE -ne 0) { Fail "basic-pitch install failed" }

# ---------------------------------------------------------------- 6. Models
if (-not $SkipModels) {
    Step "Downloading model weights into models\ (about 1.1 GB, once)"
    & $Py (Join-Path $App "scripts\download_models.py")
    if ($LASTEXITCODE -ne 0) { Write-Host "Some models failed; the app falls back to classical DSP for those." -ForegroundColor Yellow }
}

# ---------------------------------------------------------------- 7. Self-check
Step "Self-check"
& $Py -m dissector.selfcheck
Write-Host "`nSetup complete. Start the app with start.bat" -ForegroundColor Green
