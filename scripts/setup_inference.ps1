# Run from the project root:  powershell -ExecutionPolicy Bypass -File scripts\setup_inference.ps1
$ErrorActionPreference = "Stop"
function Check { if ($LASTEXITCODE -ne 0) { throw "Previous command failed" } }

py -3.11 -m venv .venv; Check
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install --upgrade pip; Check
& $py -m pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu126; Check
& $py -m pip install -r environments\requirements-inference.txt; Check

New-Item -ItemType Directory -Force external, artifacts\checkpoints | Out-Null
if (-not (Test-Path external\GenD)) { git clone https://github.com/yermandy/GenD.git external\GenD; Check }
if (-not (Test-Path external\aasist)) { git clone https://github.com/clovaai/aasist.git external\aasist; Check }
Copy-Item external\aasist\models\weights\AASIST-L.pth artifacts\checkpoints\

# Face detector (InsightFace buffalo_l: non-commercial research use only)
if (-not (Test-Path artifacts\checkpoints\det_10g.onnx)) {
    Invoke-WebRequest https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip -OutFile buffalo_l.zip
    Expand-Archive buffalo_l.zip -DestinationPath buffalo_tmp -Force
    Copy-Item (Get-ChildItem buffalo_tmp -Recurse -Filter det_10g.onnx).FullName artifacts\checkpoints\
    Remove-Item buffalo_l.zip, buffalo_tmp -Recurse -Force
}

if (-not (Test-Path .env)) {
    "GEND_REPO_PATH=external\GenD`nAASIST_REPO_PATH=external\aasist" | Set-Content .env -Encoding ascii
}
& $py -m unittest discover -s tests; Check
Write-Host "Setup complete."
