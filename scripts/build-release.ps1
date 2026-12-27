$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$env:CARGO_HOME = Join-Path $root '.tools\cargo'
$env:RUSTUP_HOME = Join-Path $root '.tools\rustup'
$env:PATH = (Join-Path $env:CARGO_HOME 'bin') + ';' + $env:PATH

cargo build --release --manifest-path (Join-Path $root 'agent\Cargo.toml')
if ($LASTEXITCODE -ne 0) { throw 'Release agent build failed' }

Push-Location (Join-Path $root 'app')
try {
    npx tauri build
    if ($LASTEXITCODE -ne 0) { throw 'Desktop release build failed' }
} finally {
    Pop-Location
}

$bundle = Join-Path $root 'app\src-tauri\target\release\bundle\nsis'
$files = Get-ChildItem $bundle -Filter '*.exe'
$lines = foreach ($file in $files) {
    $hash = (Get-FileHash $file.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
    "$hash  $($file.Name)"
}
$checksums = Join-Path $bundle 'SHA256SUMS'
[System.IO.File]::WriteAllLines($checksums, $lines)
if ($env:EGGPLANT_RELEASE_KEY) {
    'y' | ssh-keygen -Y sign -f $env:EGGPLANT_RELEASE_KEY -n eggplant-runtime $checksums
}
Write-Output "Release artifacts: $bundle"
