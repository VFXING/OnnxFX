# Builds OnnxFX.ofx.bundle plus the test tools (Release, Visual Studio 2022 x64), and the After Effects /
# Premiere Pro plug-in (build\ae\OnnxFX) when the After Effects SDK is found. -AeSdkDir sets the SDK's
# Examples folder; the build remembers it.
param([string]$AeSdkDir)
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
# Prefer cmake on PATH, else the copy bundled with any Visual Studio 2022 edition.
$cmake = (Get-Command cmake -ErrorAction SilentlyContinue).Source
if (-not $cmake) {
    $cmake = Get-ChildItem 'C:\Program Files\Microsoft Visual Studio\2022\*\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe' -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty FullName
}
if (-not $cmake) { throw 'cmake not found: install Visual Studio 2022 with "Desktop development with C++"' }

python (Join-Path $root 'tools\make_test_model.py')
if ($LASTEXITCODE) { throw 'model generation failed' }

$sdkArg = @(); if ($AeSdkDir) { $sdkArg = @("-DAE_SDK_DIR=$AeSdkDir") }
& $cmake -S $root -B (Join-Path $root 'build') -G 'Visual Studio 17 2022' -A x64 @sdkArg
if ($LASTEXITCODE) { throw 'configure failed' }
& $cmake --build (Join-Path $root 'build') --config Release
if ($LASTEXITCODE) { throw 'build failed' }
Write-Host "Bundle: $(Join-Path $root 'build\bundle\OnnxFX.ofx.bundle')"
