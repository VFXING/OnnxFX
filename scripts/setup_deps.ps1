# Downloads the native dependencies into third_party/onnxruntime from the official NuGet packages:
#   Microsoft.ML.OnnxRuntime.DirectML 1.24.4  -> include/*.h, bin/onnxruntime.dll
#   Microsoft.AI.DirectML 1.15.4              -> bin/DirectML.dll (+ its licence)
# Packages are checked against known SHA-256 hashes before anything is extracted.
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.IO.Compression.FileSystem
$root = Split-Path $PSScriptRoot -Parent
$dest = Join-Path $root 'third_party\onnxruntime'
$cache = Join-Path $root 'build\deps'

$packages = @(
    @{ Id = 'microsoft.ml.onnxruntime.directml'; Version = '1.24.4'; Sha256 = '57E9F11B73437BEF7A309496135D4C1F96B1A8E9DDBA60013FA27BFC1D788681' },
    @{ Id = 'microsoft.ai.directml'; Version = '1.15.4'; Sha256 = '4E7CB7DDCE8CF837A7A75DC029209B520CA0101470FCDF275C1F49736A3615B9' }
)

New-Item -ItemType Directory -Force $cache, "$dest\bin", "$dest\include", "$dest\licenses" | Out-Null
foreach ($p in $packages) {
    $file = Join-Path $cache "$($p.Id).$($p.Version).nupkg"
    if (-not (Test-Path $file)) {
        $url = "https://api.nuget.org/v3-flatcontainer/$($p.Id)/$($p.Version)/$($p.Id).$($p.Version).nupkg"
        Write-Host "Downloading $url"
        Invoke-WebRequest $url -OutFile $file
    }
    $hash = (Get-FileHash $file -Algorithm SHA256).Hash
    if ($hash -ne $p.Sha256) { Remove-Item $file; throw "SHA-256 mismatch for $($p.Id) $($p.Version): $hash" }
    $out = Join-Path $cache "$($p.Id).$($p.Version)"
    if (-not (Test-Path $out)) { [IO.Compression.ZipFile]::ExtractToDirectory($file, $out) }  # .nupkg is a zip
}

$ort = Join-Path $cache 'microsoft.ml.onnxruntime.directml.1.24.4'
$dml = Join-Path $cache 'microsoft.ai.directml.1.15.4'
Copy-Item -Force "$ort\build\native\include\*.h" "$dest\include"
Copy-Item -Force "$ort\runtimes\win-x64\native\onnxruntime.dll" "$dest\bin"
Copy-Item -Force "$dml\bin\x64-win\DirectML.dll" "$dest\bin"
Copy-Item -Force "$ort\LICENSE" "$dest\licenses\onnxruntime-LICENSE.txt"
Copy-Item -Force "$dml\LICENSE.txt" "$dest\licenses\DirectML-LICENSE.txt"
Copy-Item -Force "$ort\ThirdPartyNotices.txt" "$dest\licenses\onnxruntime-ThirdPartyNotices.txt"
Copy-Item -Force "$dml\ThirdPartyNotices.txt" "$dest\licenses\DirectML-ThirdPartyNotices.txt"
Write-Host "Dependencies ready in $dest"
