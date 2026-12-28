<#
.SYNOPSIS
Creates isolated Python virtual environments on Windows 11 (RTX 4050 6 GB VRAM)
for the core pipeline and each incompatible specialist detector.
#>

$ErrorActionPreference = "Stop"

Write-Host "=== 1. Creating Core Environment (.venv-core, Python 3.11/3.12) ===" -ForegroundColor Cyan
py -3.12 -m venv .venv-core
.\.venv-core\Scripts\python.exe -m pip install --upgrade pip
.\.venv-core\Scripts\pip.exe install -r environments\requirements-core.txt
# Install PyTorch CUDA wheel matching your driver (uncomment after verifying nvidia-smi CUDA version):
# .\.venv-core\Scripts\pip.exe install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
.\.venv-core\Scripts\pip.exe install -e . --no-deps

Write-Host "=== 2. Creating Isolated GenD Environment (.venv-gend, Python 3.12) ===" -ForegroundColor Cyan
py -3.12 -m venv .venv-gend
.\.venv-gend\Scripts\python.exe -m pip install --upgrade pip
.\.venv-gend\Scripts\pip.exe install -r environments\requirements-gend.txt

Write-Host "=== 3. Creating Isolated AASIST Environment (.venv-aasist, Python 3.12) ===" -ForegroundColor Cyan
py -3.12 -m venv .venv-aasist
.\.venv-aasist\Scripts\python.exe -m pip install --upgrade pip
.\.venv-aasist\Scripts\pip.exe install -r environments\requirements-aasist.txt

Write-Host "=== 4. Optional Isolated BA-TFD+ Environment (.venv-batfd, Python 3.10 REQUIRED) ===" -ForegroundColor Yellow
if (Get-Command py -ErrorAction SilentlyContinue) {
    try {
        py -3.10 -m venv .venv-batfd
        .\.venv-batfd\Scripts\python.exe -m pip install --upgrade pip
        .\.venv-batfd\Scripts\pip.exe install -r environments\requirements-batfd.txt
    } catch {
        Write-Warning "Python 3.10 not found; skipping .venv-batfd. Install Python 3.10 for BA-TFD+ isolation."
    }
}

Write-Host "`n=== Next: Download Official Pretrained Checkpoints (DO NOT commit to git) ===" -ForegroundColor Green
Write-Host "New-Item -ItemType Directory -Force artifacts\checkpoints | Out-Null"
Write-Host "Invoke-WebRequest -Uri 'https://raw.githubusercontent.com/clovaai/aasist/main/models/weights/AASIST-L.pth' -OutFile 'artifacts\checkpoints\AASIST-L.pth'"
Write-Host "# Optional full AASIST:"
Write-Host "Invoke-WebRequest -Uri 'https://raw.githubusercontent.com/clovaai/aasist/main/models/weights/AASIST.pth' -OutFile 'artifacts\checkpoints\AASIST.pth'"
Write-Host "# Optional BA-TFD+ (CC BY-NC 4.0 non-commercial only):"
Write-Host "Invoke-WebRequest -Uri 'https://github.com/ControlNet/LAV-DF/releases/download/pretrained_model_v2/batfd_plus_default.ckpt' -OutFile 'artifacts\checkpoints\batfd_plus_default.ckpt'"
Write-Host "# GenD_PE_L is fetched automatically by Hugging Face transformers on first run (requires internet/HF access)."
