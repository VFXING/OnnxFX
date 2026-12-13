# Copies the built Adobe plug-in (build\ae\OnnxFX) into the MediaCore plug-in folder that both
# After Effects and Premiere Pro scan. Close both apps first: they lock OnnxFX.aex while running.
#
# One-time setup (as administrator), because Premiere Pro does not follow folder links and Program
# Files is write-protected:
#   mkdir "C:\Program Files\Adobe\Common\Plug-ins\7.0\MediaCore\OnnxFX"
#   icacls "C:\Program Files\Adobe\Common\Plug-ins\7.0\MediaCore\OnnxFX" /grant "%USERNAME%:(OI)(CI)M"
param([string]$Target = 'C:\Program Files\Adobe\Common\Plug-ins\7.0\MediaCore\OnnxFX')
$ErrorActionPreference = 'Stop'
$src = Join-Path (Split-Path $PSScriptRoot -Parent) 'build\ae\OnnxFX'
if (-not (Test-Path "$src\OnnxFX.aex")) { throw "not built yet: $src (run scripts\build.ps1)" }
if (Get-Process AfterFX, 'Adobe Premiere Pro' -ErrorAction SilentlyContinue) { throw 'close After Effects and Premiere Pro first' }
if ((Get-Item $Target -ErrorAction SilentlyContinue).LinkType) { throw "$Target is a link; Premiere Pro ignores links. Make it a real folder (see the top of this script)." }
robocopy $src $Target /MIR /NJH /NJS /NP | Out-Null
if ($LASTEXITCODE -ge 8) { throw "robocopy failed ($LASTEXITCODE)" }
Write-Host "Deployed to $Target"
exit 0  # robocopy returns 1 when it copied files
