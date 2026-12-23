# One-click local start on Windows: sets up everything on first run, then serves
# the dashboard, API and phone page together on one port (8000).
#   Double-click start.bat, or:  powershell -ExecutionPolicy Bypass -File start.ps1
#   start.ps1 -Rebuild    rebuild the dashboard after a git pull
#   start.ps1 -NoML       skip YOLO/face models (fast check of the web stack)
param([switch]$Rebuild, [switch]$NoML)
$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$backend = Join-Path $root "backend"
$dashboard = Join-Path $root "dashboard"

function Need($cmd, $hint) {
    if (-not (Get-Command $cmd -ErrorAction SilentlyContinue)) { Write-Host "Missing: $cmd. $hint" -ForegroundColor Red; exit 1 }
}
Need "py" "Install Python 3.12 from python.org (tick 'Add to PATH' and the 'py launcher')."
Need "npm" "Install Node.js 20 LTS from nodejs.org."

# 1. Python environment
$venvPy = Join-Path $backend ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPy)) {
    Write-Host "== Creating Python 3.12 environment (first run only) ==" -ForegroundColor Cyan
    & py -3.12 -m venv (Join-Path $backend ".venv")
    if ($LASTEXITCODE -ne 0) { Write-Host "Python 3.12 not found. Install it: winget install Python.Python.3.12" -ForegroundColor Red; exit 1 }
}
$stamp = Join-Path $backend ".venv\.req-installed"
$req = Join-Path $backend "requirements.txt"
if (-not (Test-Path $stamp) -or (Get-Item $req).LastWriteTime -gt (Get-Item $stamp).LastWriteTime) {
    Write-Host "== Installing Python packages (several minutes the first time) ==" -ForegroundColor Cyan
    & $venvPy -m pip install --upgrade pip
    & $venvPy -m pip install -r $req
    if ($LASTEXITCODE -ne 0) { Write-Host "pip install failed, see the error above." -ForegroundColor Red; exit 1 }
    New-Item -ItemType File -Force -Path $stamp | Out-Null
}

# 2. Config and models
$envFile = Join-Path $backend ".env"
if (-not (Test-Path $envFile)) { Copy-Item (Join-Path $backend ".env.example") $envFile }
Push-Location $backend
if (-not $NoML -and -not (Test-Path (Join-Path $backend "models\.downloaded"))) {
    Write-Host "== Downloading models (first run only) ==" -ForegroundColor Cyan
    & $venvPy scripts\download_models.py --small --reid
    if ($LASTEXITCODE -eq 0) { New-Item -ItemType File -Force -Path (Join-Path $backend "models\.downloaded") | Out-Null }
    else { Write-Host "Model download had errors; the server still starts and fetches YOLO on first use." -ForegroundColor Yellow }
}
Pop-Location

# 3. Dashboard build (served by the backend on the same port)
if ($Rebuild -or -not (Test-Path (Join-Path $dashboard "dist\index.html"))) {
    Write-Host "== Building the dashboard ==" -ForegroundColor Cyan
    Push-Location $dashboard
    npm install
    if ($LASTEXITCODE -ne 0) { Pop-Location; Write-Host "npm install failed." -ForegroundColor Red; exit 1 }
    npm run build
    if ($LASTEXITCODE -ne 0) { Pop-Location; Write-Host "Dashboard build failed." -ForegroundColor Red; exit 1 }
    Pop-Location
}

# 4. HTTPS certificate (phones need HTTPS for camera, GPS and motion)
$key = Join-Path $root "certs\key.pem"; $cert = Join-Path $root "certs\cert.pem"
if (-not (Test-Path $cert) -and (Get-Command mkcert -ErrorAction SilentlyContinue)) {
    & powershell -ExecutionPolicy Bypass -File (Join-Path $backend "scripts\make_certs.ps1")
}
$uvArgs = @("-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000")
if (Test-Path $cert) { $uvArgs += @("--ssl-keyfile", $key, "--ssl-certfile", $cert); $scheme = "https" }
else { $scheme = "http"; Write-Host "No certificate (install mkcert for phone sensors: winget install FiloSottile.mkcert). Starting on plain HTTP; fine for the laptop browser." -ForegroundColor Yellow }

if ($NoML) { $env:ML_ENABLED = "false" }
Write-Host ""
Write-Host "  Dashboard:  $($scheme)://localhost:8000" -ForegroundColor Green
Write-Host "  Login:      admin / admin123  (change ADMIN_PASSWORD in backend\.env)" -ForegroundColor Green
Write-Host "  Health:     $($scheme)://localhost:8000/api/health" -ForegroundColor Green
Write-Host "  Press Ctrl+C to stop."
Write-Host ""
Start-Job -ScriptBlock { param($u) Start-Sleep 6; Start-Process $u } -ArgumentList "$($scheme)://localhost:8000" | Out-Null
Push-Location $backend
try { & $venvPy @uvArgs } finally { Pop-Location }
