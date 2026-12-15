<#
  Starts the Song Dissector server (localhost only) and opens the browser.
  Usage: start.bat   or   powershell -ExecutionPolicy Bypass -File start.ps1 [-Port 8765] [-NoBrowser]
#>
param([int]$Port = 8765, [switch]$NoBrowser)

$App = $PSScriptRoot
$Py = Join-Path $App ".venv\Scripts\python.exe"
if (-not (Test-Path $Py)) {
    Write-Host "Not set up yet. Run setup.ps1 first (or double-click setup.bat)." -ForegroundColor Red
    Read-Host "Press Enter to close"; exit 1
}
$env:TORCH_HOME = Join-Path $App "models\torch"
$ffbin = Join-Path $App "tools\ffmpeg\bin"
if (Test-Path $ffbin) { $env:PATH = "$ffbin;$env:PATH" }

$url = "http://127.0.0.1:$Port/"
if (-not $NoBrowser) {
    # Open the browser as soon as the server answers.
    Start-Job -ScriptBlock {
        param($u)
        for ($i = 0; $i -lt 120; $i++) {
            try { Invoke-WebRequest "$($u)api/health" -UseBasicParsing -TimeoutSec 1 | Out-Null; Start-Process $u; return } catch { Start-Sleep -Milliseconds 500 }
        }
    } -ArgumentList $url | Out-Null
}
Write-Host "Song Dissector running at $url  (Ctrl+C to stop)" -ForegroundColor Green
& $Py -m server --host 127.0.0.1 --port $Port
