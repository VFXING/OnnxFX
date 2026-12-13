# Builds the release (unsigned):
#   dist\OnnxFX-<version>-win64.zip        the OpenFX bundle, for a manual install
#   dist\OnnxFX-<version>-win64-adobe.zip  the After Effects / Premiere Pro folder, for a manual install
#   dist\OnnxFX-<version>-win64-setup.exe  Inno Setup 6 installer with both, each one optional
# The Adobe plug-in needs the After Effects SDK at build time (see CMakeLists.txt, AE_SDK_DIR).
# The release bundle has the shipped effects only (not the Probe test effect) and the licence texts.
param([string]$Version = '0.1.0')
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$shipped = @('depth', 'matte', 'selfie', 'lineart', 'object', 'style', 'edges', 'sky')

& (Join-Path $PSScriptRoot 'setup_deps.ps1')
& (Join-Path $PSScriptRoot 'get_models.ps1')
& (Join-Path $PSScriptRoot 'build.ps1')

$dist = Join-Path $root 'dist'
$bundle = Join-Path $dist 'OnnxFX.ofx.bundle'
if (Test-Path $bundle) { Remove-Item -Recurse -Force $bundle }   # our own build output only
New-Item -ItemType Directory -Force "$bundle\Contents\Win64", "$bundle\Contents\Resources\effects", "$bundle\Contents\Resources\licenses" | Out-Null
Copy-Item (Join-Path $root 'build\bundle\OnnxFX.ofx.bundle\Contents\Win64\*') "$bundle\Contents\Win64"
foreach ($e in $shipped) { Copy-Item -Recurse (Join-Path $root "effects\$e") "$bundle\Contents\Resources\effects\$e" }

$lic = "$bundle\Contents\Resources\licenses"
Copy-Item (Join-Path $root 'LICENSE') "$lic\OnnxFX-LICENSE.txt"
Copy-Item (Join-Path $root 'THIRD_PARTY_NOTICES.md') "$lic\THIRD_PARTY_NOTICES.md"
Copy-Item (Join-Path $root 'third_party\openfx\LICENSE.md') "$lic\OpenFX-LICENSE.md"
Copy-Item (Join-Path $root 'third_party\onnxruntime\licenses\*') $lic
Copy-Item (Join-Path $root 'third_party\model-licenses\*') $lic

# Every shipped effect must have its model files, or it would be skipped silently at scan time.
& (Join-Path $root 'build\Release\manifest_test.exe') "$bundle\Contents\Resources\effects" | Tee-Object -Variable mt | Out-Null
$loaded = @($mt | Select-String '^\s+loaded ').Count
if ($loaded -ne $shipped.Count) { $mt; throw "only $loaded of $($shipped.Count) effects load from the release bundle" }

# The Adobe folder: the .aex and the renamed runtime, plus the same effects and licence texts.
$adobeBuild = Join-Path $root 'build\ae\OnnxFX'
if (-not (Test-Path "$adobeBuild\OnnxFX.aex")) { throw "Adobe plug-in not built: $adobeBuild\OnnxFX.aex (set AE_SDK_DIR)" }
$adobe = Join-Path $dist 'OnnxFX-Adobe\OnnxFX'
if (Test-Path (Split-Path $adobe)) { Remove-Item -Recurse -Force (Split-Path $adobe) }   # our own build output only
New-Item -ItemType Directory -Force $adobe | Out-Null
Copy-Item "$adobeBuild\OnnxFX.aex", "$adobeBuild\onnxfx_ort.bin", "$adobeBuild\onnxfx_dml.bin" $adobe
Copy-Item -Recurse "$bundle\Contents\Resources\effects", $lic $adobe

$zip = Join-Path $dist "OnnxFX-$Version-win64.zip"
if (Test-Path $zip) { Remove-Item $zip }
Compress-Archive -Path $bundle -DestinationPath $zip -CompressionLevel Optimal
$zipAdobe = Join-Path $dist "OnnxFX-$Version-win64-adobe.zip"
if (Test-Path $zipAdobe) { Remove-Item $zipAdobe }
Compress-Archive -Path $adobe -DestinationPath $zipAdobe -CompressionLevel Optimal

$iscc = @("${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe", "$env:ProgramFiles\Inno Setup 6\ISCC.exe") | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $iscc) { throw 'Inno Setup 6 not found (https://jrsoftware.org/isinfo.php)' }
& $iscc /Q "/DMyVersion=$Version" "/DBundleDir=$bundle" "/DAdobeSrc=$adobe" "/O$dist" (Join-Path $root 'installer\onnxfx.iss')
if ($LASTEXITCODE) { throw 'installer build failed' }

Get-ChildItem $dist -File | ForEach-Object { '{0}  {1:N0} bytes  SHA-256 {2}' -f $_.Name, $_.Length, (Get-FileHash $_.FullName).Hash }
