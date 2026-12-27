$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$env:CARGO_HOME = Join-Path $root '.tools\cargo'
$env:RUSTUP_HOME = Join-Path $root '.tools\rustup'
$env:PATH = (Join-Path $env:CARGO_HOME 'bin') + ';' + $env:PATH
$env:EGGPLANT_PROJECT = $root
$env:EGGPLANT_PYTHON = Join-Path (Split-Path -Parent $root) '.venv\Scripts\python.exe'
$env:EGGPLANT_AGENT = Join-Path $root 'agent\target\debug\eggplant-agent.exe'

cargo build --manifest-path (Join-Path $root 'agent\Cargo.toml')
if ($LASTEXITCODE -ne 0) { throw 'Agent build failed' }

Push-Location (Join-Path $root 'app')
try {
    if (-not (Test-Path 'node_modules')) { npm install }
    npx tauri build --debug --no-bundle
    if ($LASTEXITCODE -ne 0) { throw 'UI build failed' }
} finally {
    Pop-Location
}
