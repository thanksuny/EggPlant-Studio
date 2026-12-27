$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$env:CARGO_HOME = Join-Path $root '.tools\cargo'
$env:RUSTUP_HOME = Join-Path $root '.tools\rustup'
$env:PATH = (Join-Path $env:CARGO_HOME 'bin') + ';' + $env:PATH
$env:EGGPLANT_PROJECT = $root
$env:EGGPLANT_PYTHON = Join-Path (Split-Path -Parent $root) '.venv\Scripts\python.exe'
$env:EGGPLANT_AGENT = Join-Path $root 'agent\target\debug\eggplant-agent.exe'

Push-Location (Join-Path $root 'app')
try {
    npx tauri dev
} finally {
    Pop-Location
}
