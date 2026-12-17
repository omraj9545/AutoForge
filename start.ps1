param([int]$Port = 8000, [switch]$SkipInstall)
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    $env:UV_PYTHON_INSTALL_DIR = Join-Path $PSScriptRoot '.python'
    $env:UV_CACHE_DIR = Join-Path $PSScriptRoot 'data/.cache/uv'
    $env:npm_config_cache = Join-Path $PSScriptRoot 'data/.cache/npm'
    $env:TEMP = Join-Path $PSScriptRoot 'data/.cache/tmp'
    $env:TMP = $env:TEMP
    New-Item -ItemType Directory -Force -Path $env:TEMP | Out-Null
    if (-not (Get-Command uv -ErrorAction SilentlyContinue)) { throw 'Install uv first: https://docs.astral.sh/uv/getting-started/installation/' }
    if (-not (Get-Command npm -ErrorAction SilentlyContinue)) { throw 'Install Node.js 22 or newer, then rerun this script.' }
    if (-not $SkipInstall) {
        uv sync --frozen --extra dev
        if ($LASTEXITCODE -ne 0) { throw 'Python dependency installation failed.' }
        Push-Location frontend
        try {
            npm.cmd ci
            if ($LASTEXITCODE -ne 0) { throw 'Frontend dependency installation failed.' }
            npm.cmd run build
            if ($LASTEXITCODE -ne 0) { throw 'Frontend build failed.' }
        } finally { Pop-Location }
    }
    Write-Host "AutoForge: http://127.0.0.1:$Port  |  API docs: http://127.0.0.1:$Port/docs"
    & .venv/Scripts/python.exe -m autoforge.cli --port $Port
} finally { Pop-Location }
