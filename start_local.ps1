# Starts TrueSight on http://localhost:8000 (this computer only). Uses the GPU when available.
# Usage: double-click start_local.bat   - press Ctrl+C (or close the window) to stop.

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$backend = Join-Path $root "backend"
$python = Join-Path $backend ".venv\Scripts\python.exe"
$port = 8000

Write-Host ""
Write-Host "  TrueSight (localhost)" -ForegroundColor Green
Write-Host "  ---------------------"
if (-not (Test-Path $python)) { throw "Python venv not found at $python. See README 'Run locally'." }

# Free the port if an old TrueSight is still running.
$old = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue
if ($old) { $old | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue } }

# Build the website once (the API serves it at /).
if (-not (Test-Path (Join-Path $root "frontend\dist\index.html"))) {
    Write-Host "  Building website..."
    Push-Location (Join-Path $root "frontend"); npm install --no-audit --no-fund | Out-Null; npm run build | Out-Null; Pop-Location
}

$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:PYTHONWARNINGS = "ignore"
Write-Host "  Loading AI models (about 30-60 s)..."
$server = Start-Process -FilePath $python -WorkingDirectory $backend -PassThru -NoNewWindow `
    -ArgumentList "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "$port"
try {
    for ($i = 0; $i -lt 120; $i++) {
        Start-Sleep -Seconds 2
        if ($server.HasExited) { throw "Server stopped unexpectedly (see messages above)." }
        try { $h = Invoke-RestMethod "http://127.0.0.1:$port/api/health" -TimeoutSec 3 } catch { continue }
        if ($h.models.state -in @("ready", "degraded")) { break }
    }
    Write-Host ""
    Write-Host ("  READY  ->  http://localhost:{0}   (database: {1}, device: {2})" -f $port, $h.database.mode, $h.models.device) -ForegroundColor Green
    Write-Host "  Demo clips: $root\demo_samples"
    Write-Host "  Keep this window open during the demo. Press Ctrl+C to stop."
    Start-Process "http://localhost:$port"
    Wait-Process -Id $server.Id
}
finally {
    if (-not $server.HasExited) { Stop-Process -Id $server.Id -Force }
}
