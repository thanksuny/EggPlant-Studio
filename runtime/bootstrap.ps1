param(
    [Parameter(Mandatory = $true)][string]$Root,
    [Parameter(Mandatory = $true)][string]$Shared,
    [string]$UvPath = ''
)
$ErrorActionPreference = 'Stop'
$tools = Join-Path $Shared 'tools'
$downloads = Join-Path $Shared 'downloads'
$venv = Join-Path $Shared 'venv'
New-Item -ItemType Directory -Force -Path $tools, $downloads | Out-Null

$uv = $UvPath
if (-not $uv -and $env:EGGPLANT_UV) { $uv = $env:EGGPLANT_UV }
if (-not $uv) {
    $command = Get-Command uv.exe -ErrorAction SilentlyContinue
    if ($command) { $uv = $command.Source }
}
if (-not $uv) {
    $manifest = Get-Content (Join-Path $Root 'manifests\bootstrap.json') -Raw | ConvertFrom-Json
    if (-not $manifest.uv.sha256) { throw 'The uv bootstrap hash is not published yet' }
    $archive = Join-Path $downloads 'uv.zip'
    $executable = Join-Path $tools 'uv.exe'
    if (-not (Test-Path $executable)) {
        curl.exe -fL --retry 5 --retry-all-errors -C - -o $archive $manifest.uv.url
        if ($LASTEXITCODE -ne 0) {
            curl.exe -fL --retry 5 --retry-all-errors -C - -o $archive $manifest.uv.mirror
        }
        if ($LASTEXITCODE -ne 0) { throw 'uv bootstrap download failed' }
        $actual = (Get-FileHash $archive -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($actual -ne $manifest.uv.sha256.ToLowerInvariant()) { throw 'uv bootstrap hash mismatch' }
        tar.exe -xf $archive -C $tools
    }
    $uv = $executable
}

$env:UV_PYTHON_INSTALL_DIR = Join-Path $Shared 'python'
if (-not $env:UV_CACHE_DIR) { $env:UV_CACHE_DIR = Join-Path $Shared 'cache' }
& $uv python install 3.11
if ($LASTEXITCODE -ne 0) { throw 'Python installation failed' }
$python = Join-Path $venv 'Scripts\python.exe'
if (-not (Test-Path $python)) {
    & $uv venv --python 3.11 $venv
    if ($LASTEXITCODE -ne 0) { throw 'Virtual environment creation failed' }
}
$requirements = Join-Path $Root 'runtime\requirements-lock.txt'
$hash = (Get-FileHash $requirements -Algorithm SHA256).Hash
$marker = Join-Path $Shared 'requirements.sha256'
$current = if (Test-Path $marker) { (Get-Content $marker -Raw).Trim() } else { '' }
if ($current -ne $hash) {
    & $uv pip install --no-deps --python $python --index-url https://mirrors.aliyun.com/pypi/simple --extra-index-url https://download.pytorch.org/whl/cpu -r $requirements
    if ($LASTEXITCODE -ne 0) { throw 'Training dependency installation failed' }
    [System.IO.File]::WriteAllText($marker, $hash)
}
Write-Output $python
