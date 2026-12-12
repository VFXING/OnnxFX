# Installs ONLY OnnxFX.ofx.bundle into the standard OpenFX folder (needs admin; Windows asks you).
# Other plug-ins in that folder are never touched. Close DaVinci Resolve first.
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$src = Join-Path $root 'build\bundle\OnnxFX.ofx.bundle'
$dstDir = 'C:\Program Files\Common Files\OFX\Plugins'
$dst = Join-Path $dstDir 'OnnxFX.ofx.bundle'
if (-not (Test-Path $src)) { throw "Build first: $src not found" }

$isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $isAdmin) {
    Start-Process powershell -Verb RunAs -Wait -ArgumentList @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', "`"$PSCommandPath`"")
    if (Test-Path (Join-Path $dst 'Contents\Win64\OnnxFX.ofx')) { Write-Host "Installed: $dst" } else { throw 'Install did not complete' }
    return
}
New-Item -ItemType Directory -Force $dstDir | Out-Null
if (Test-Path $dst) { Remove-Item -Recurse -Force $dst }   # our own bundle only
$legacy = Join-Path $dstDir 'OnnxFXProbe.ofx.bundle'         # name used by early development builds
if (Test-Path $legacy) { Remove-Item -Recurse -Force $legacy }
Copy-Item -Recurse $src $dst
Write-Host "Installed: $dst"
