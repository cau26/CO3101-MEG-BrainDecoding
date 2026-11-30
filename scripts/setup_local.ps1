# Setup local Python virtual environment with CUDA PyTorch (NVIDIA GPU; cu128 cần cho RTX 50xx)
param(
    [string]$CudaIndex = "https://download.pytorch.org/whl/cu128",
    [switch]$CpuOnly
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

if (-not (Test-Path ".venv")) {
    Write-Host "[1/3] Creating .venv..." -ForegroundColor Cyan
    python -m venv .venv
}

$Py = Join-Path $RepoRoot ".venv\Scripts\python.exe"
& $Py -m pip install --upgrade pip

if ($CpuOnly) {
    Write-Host "[2/3] Installing PyTorch (CPU)..." -ForegroundColor Yellow
    & $Py -m pip install torch
} else {
    Write-Host "[2/3] Installing PyTorch (CUDA)..." -ForegroundColor Cyan
    & $Py -m pip install torch --index-url $CudaIndex
}

Write-Host "[3/3] Installing project dependencies..." -ForegroundColor Cyan
& $Py -m pip install -r requirements.txt

Write-Host "`nDone! Checking PyTorch & CUDA:" -ForegroundColor Green
& $Py -c "import torch, pnpl, h5py; print('torch:', torch.__version__, '| cuda:', torch.cuda.is_available(), '| gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
