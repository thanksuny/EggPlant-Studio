$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
& g++ -O3 -shared -march=x86-64 -mavx2 -mno-avxvnni -static-libgcc -static-libstdc++ `
    "$root\kernels\ternary_avx2.cpp" -o "$root\kernels\ternary_avx2.dll"
if ($LASTEXITCODE -ne 0) {
    throw "Kernel build failed with exit code $LASTEXITCODE"
}
