# RobotOps ground-copilot kit: Windows setup (ASUS Vivobook, Windows 10/11).
# Run from the repo root:
#   powershell -ExecutionPolicy Bypass -File deploy\setup_windows.ps1
# It creates .venv, installs the Python packages, and runs deploy\doctor.py.
$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo

Write-Host "== RobotOps setup =="
Write-Host "Repo: $repo"

$candidates = @(
    @("py", "-3.12"), @("py", "-3.11"), @("py", "-3.10"), @("py", "-3"), @("python", "")
)
$pyExe = $null
$pyPrefix = @()
$pyVer = ""
foreach ($c in $candidates) {
    $exe = $c[0]
    $prefix = @()
    if ($c[1] -ne "") { $prefix = @($c[1]) }
    if (-not (Get-Command $exe -ErrorAction SilentlyContinue)) { continue }
    try {
        $ver = & $exe @prefix --version 2>$null
        if ($LASTEXITCODE -eq 0 -and $ver -match "Python 3\.(1[0-3])\.") {
            $pyExe = $exe
            $pyPrefix = $prefix
            $pyVer = $ver
            break
        }
    } catch { }
}
if (-not $pyExe) {
    Write-Host ""
    Write-Host "Python 3.10 - 3.13 was not found."
    Write-Host "Install Python 3.12 from https://www.python.org/downloads/windows/"
    Write-Host "Tick 'Add python.exe to PATH' in the installer, open a new terminal, and run this script again."
    exit 1
}
Write-Host "Python: $pyVer"

if (-not (Test-Path ".venv")) {
    Write-Host "Creating .venv ..."
    & $pyExe @pyPrefix -m venv .venv
    if ($LASTEXITCODE -ne 0) { Write-Host "ERROR: could not create .venv"; exit 1 }
}
$vpy = Join-Path $repo ".venv\Scripts\python.exe"

Write-Host "Installing packages (CPU torch, transformers, peft, opencv). This takes a few minutes ..."
& $vpy -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { Write-Host "ERROR: pip upgrade failed"; exit 1 }
& $vpy -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
if ($LASTEXITCODE -ne 0) { Write-Host "ERROR: torch install failed"; exit 1 }
& $vpy -m pip install -r deploy\requirements.txt
if ($LASTEXITCODE -ne 0) { Write-Host "ERROR: requirements install failed"; exit 1 }

New-Item -ItemType Directory -Force deploy_out | Out-Null
Write-Host "Running the doctor ..."
& $vpy deploy\doctor.py --out deploy_out\doctor.txt

Write-Host ""
Write-Host "Setup finished. Next commands:"
Write-Host "  .venv\Scripts\python.exe deploy\selftest.py --tiny"
Write-Host "  .venv\Scripts\python.exe deploy\bench_local.py --limit 3"
Write-Host "  .venv\Scripts\python.exe deploy\copilot.py --camera 0 --mode guard"
