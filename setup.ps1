# ══════════════════════════════════════════════════════════════════════════════
#  VisionTrack — setup.ps1
#  PowerShell alternative to Makefile (no external tools required)
#
#  Usage:
#    .\setup.ps1              — create venv + install packages + launch app
#    .\setup.ps1 -Action venv     — only create venv
#    .\setup.ps1 -Action install  — only install packages
#    .\setup.ps1 -Action run      — only launch app
#    .\setup.ps1 -Action check    — verify imports + CUDA
#    .\setup.ps1 -Action clean    — delete venv
# ══════════════════════════════════════════════════════════════════════════════

param(
    [ValidateSet("all", "venv", "install", "run", "check", "clean", "help")]
    [string]$Action = "all"
)

$VENV_DIR    = "venv"
$PYTHON      = "python"
$VENV_PYTHON = "$VENV_DIR\Scripts\python.exe"
$VENV_PIP    = "$VENV_DIR\Scripts\pip.exe"
$STREAMLIT   = "$VENV_DIR\Scripts\streamlit.exe"

# ── Colors ────────────────────────────────────────────────────────────────────
function Write-Step  { param($msg) Write-Host "  >> $msg" -ForegroundColor Cyan }
function Write-OK    { param($msg) Write-Host "  OK  $msg" -ForegroundColor Green }
function Write-Fail  { param($msg) Write-Host "  ERR $msg" -ForegroundColor Red }
function Write-Title { param($msg) Write-Host "`n$msg" -ForegroundColor Yellow }

# ── Helpers ───────────────────────────────────────────────────────────────────
function Assert-Python {
    if (-not (Get-Command $PYTHON -ErrorAction SilentlyContinue)) {
        Write-Fail "Python not found. Install Python 3.9+ and add it to PATH."
        exit 1
    }
    $ver = & $PYTHON --version 2>&1
    Write-OK "Found $ver"
}

function Assert-Venv {
    if (-not (Test-Path $VENV_PYTHON)) {
        Write-Fail "venv not found. Run: .\setup.ps1 -Action venv"
        exit 1
    }
}

# ── Actions ───────────────────────────────────────────────────────────────────
function Invoke-Venv {
    Write-Title "[1/3] Creating virtual environment..."
    Assert-Python
    & $PYTHON -m venv $VENV_DIR
    if ($LASTEXITCODE -ne 0) { Write-Fail "venv creation failed"; exit 1 }
    Write-OK "Virtual environment created at .\$VENV_DIR"
}

function Invoke-Install {
    Write-Title "[2/3] Installing packages..."
    Assert-Venv
    & $VENV_PIP install --upgrade pip --quiet

    # Install CUDA-enabled PyTorch (cu124 compatible with CUDA 12.x)
    Write-Step "Installing PyTorch with CUDA 12.4 support..."
    & $VENV_PIP install torch torchvision --index-url https://download.pytorch.org/whl/cu124
    if ($LASTEXITCODE -ne 0) { Write-Fail "PyTorch CUDA installation failed"; exit 1 }
    Write-OK "PyTorch CUDA installed"

    Write-Step "Installing remaining dependencies..."
    & $VENV_PIP install -r requirements.txt
    if ($LASTEXITCODE -ne 0) { Write-Fail "Package installation failed"; exit 1 }
    Write-OK "All packages installed successfully"
}

function Invoke-Run {
    Write-Title "[3/3] Launching VisionTrack..."
    Assert-Venv
    if (-not (Test-Path $STREAMLIT)) {
        Write-Fail "streamlit not found in venv. Run install first."
        exit 1
    }
    Write-Step "Opening http://localhost:8501 ..."
    & $STREAMLIT run app.py
}

function Invoke-Check {
    Write-Title "Verifying installation..."
    Assert-Venv
    & $VENV_PYTHON -c "import torch, supervision, cv2, streamlit, ultralytics; print('  All imports: OK')"
    & $VENV_PYTHON -c "import torch; avail = torch.cuda.is_available(); name = torch.cuda.get_device_name(0) if avail else 'N/A'; print(f'  CUDA: {avail}  |  GPU: {name}')"
    Write-OK "Check complete"
}

function Invoke-Clean {
    Write-Title "Removing virtual environment..."
    if (Test-Path $VENV_DIR) {
        Remove-Item -Recurse -Force $VENV_DIR
        Write-OK "Removed .\$VENV_DIR"
    } else {
        Write-Step "Nothing to remove — venv folder not found"
    }
}

function Show-Help {
    Write-Host @"

  VisionTrack — setup.ps1
  ─────────────────────────────────────────────────
  .\setup.ps1                     full setup + launch
  .\setup.ps1 -Action venv        create venv only
  .\setup.ps1 -Action install     install packages only
  .\setup.ps1 -Action run         launch Streamlit app
  .\setup.ps1 -Action check       verify imports + CUDA
  .\setup.ps1 -Action clean       delete venv folder
  .\setup.ps1 -Action help        show this message
"@ -ForegroundColor Cyan
}

# ── Dispatch ─────────────────────────────────────────────────────────────────
Write-Host "`n  ═══════════════════════════════════" -ForegroundColor Blue
Write-Host "    VisionTrack Setup" -ForegroundColor Blue
Write-Host "  ═══════════════════════════════════`n" -ForegroundColor Blue

switch ($Action) {
    "all" {
        Invoke-Venv
        Invoke-Install
        Invoke-Run
    }
    "venv"    { Invoke-Venv }
    "install" { Invoke-Install }
    "run"     { Invoke-Run }
    "check"   { Invoke-Check }
    "clean"   { Invoke-Clean }
    "help"    { Show-Help }
}
