<#
.SYNOPSIS
    irodori-cpu（https://github.com/nyosegawa/irodori-cpu、Apache-2.0）の Windows 版をビルドして配布用の zip を作る。

.DESCRIPTION
    公式は Windows に対応しない方針なので、固定した版に非公式の直し（irodori-cpu-windows.patch）を当ててビルドする。
    できた zip は MaAI-SDS の GitHub Releases に置き、setup_assets.ps1 の IrodoriCpuRuntime が取ってくる
    （版や SHA-256 を変えたら setup_assets.ps1 もそろえる）。利用者が実行する必要はない。

    要るもの: git・CMake・Ninja・llvm-mingw（https://github.com/mstorsjo/llvm-mingw の ucrt-x86_64）。

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\irodori_cpu\build_windows.ps1 -LlvmMingw C:\llvm-mingw -Ninja C:\tools\ninja.exe
#>
param(
    [Parameter(Mandatory = $true)][string]$LlvmMingw,
    [string]$Ninja = "ninja",
    [string]$OutDir = ""
)

$ErrorActionPreference = "Stop"
$commit = "fe0b20cfbd13152a516fe76c061aa16d556d6adc"
$name = "irodori-cpu-0.1.8-maai.1-windows-x64"
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
if (-not $OutDir) { $OutDir = Join-Path $root "tmp\irodori-cpu" }
$src = Join-Path $OutDir "src"
$build = Join-Path $OutDir "build"
$pkg = Join-Path $OutDir $name

function Invoke-Native([string]$exe, [string[]]$arguments) {
    & $exe @arguments
    if ($LASTEXITCODE -ne 0) { throw "$exe が失敗しました（exit $LASTEXITCODE）" }
}

New-Item -ItemType Directory -Path $OutDir -Force | Out-Null
foreach ($dir in @($src, $build, $pkg)) { if (Test-Path $dir) { Remove-Item $dir -Recurse -Force } }
$env:PATH = (Join-Path $LlvmMingw "bin") + ";" + $env:PATH
Invoke-Native "git" @("-c", "core.autocrlf=false", "clone", "-q", "https://github.com/nyosegawa/irodori-cpu", $src)
Invoke-Native "git" @("-C", $src, "checkout", "-q", $commit)
Invoke-Native "git" @("-C", $src, "apply", "--ignore-whitespace", (Join-Path $PSScriptRoot "irodori-cpu-windows.patch"))
Invoke-Native "cmake" @("-S", $src, "-B", $build, "-G", "Ninja", "-DCMAKE_MAKE_PROGRAM=$Ninja", "-DCMAKE_BUILD_TYPE=Release",
    "-DCMAKE_CXX_COMPILER=clang++", "-DCMAKE_RC_COMPILER=llvm-windres")
Invoke-Native "cmake" @("--build", $build, "--target", "irodori-cpu")

New-Item -ItemType Directory -Path $pkg -Force | Out-Null
Copy-Item (Join-Path $build "irodori-cpu.exe") $pkg
Copy-Item (Join-Path $src "LICENSE") (Join-Path $pkg "LICENSE.txt")
Copy-Item (Join-Path $LlvmMingw "LICENSE.TXT") (Join-Path $pkg "LICENSE-llvm-mingw.txt")
$runtime = Join-Path $LlvmMingw "x86_64-w64-mingw32\share\mingw32"
foreach ($file in @("COPYING.MinGW-w64-runtime.txt", "COPYING.winpthreads.txt")) { Copy-Item (Join-Path $runtime $file) $pkg }
Copy-Item (Join-Path $PSScriptRoot "irodori-cpu-windows.patch") $pkg
Copy-Item (Join-Path $PSScriptRoot "README.txt") $pkg
$zip = Join-Path $OutDir "$name.zip"
if (Test-Path $zip) { Remove-Item $zip -Force }
Compress-Archive -Path (Join-Path $pkg "*") -DestinationPath $zip
Invoke-Native (Join-Path $pkg "irodori-cpu.exe") @("--version")
Write-Host "zip:     $zip"
Write-Host "sha256:  $((Get-FileHash -Algorithm SHA256 $zip).Hash.ToLower())"
