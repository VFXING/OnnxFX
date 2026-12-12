# Downloads the model files for the bundled effects into effects/<name>/, next to each manifest.
# Every file is checked against a known SHA-256 hash. All models here are Apache-2.0.
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent

$models = @(
    # Depth Anything V2 Small: https://huggingface.co/onnx-community/depth-anything-v2-small
    @{ Effect = 'depth'; File = 'depth_v2_small_fp16.onnx'; Sha256 = '2DF6223F206B5164E21F664ACE61DABEB9BB6A49B8B5A3E00510B4807D0F5B04'
       Url = 'https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model_fp16.onnx' },
    @{ Effect = 'depth'; File = 'depth_v2_small_fp32.onnx'; Sha256 = 'AFB6A5C28F3B6BF1618C6E43F02073EF9DFDC70E937502D51603E57B0A1DF10C'
       Url = 'https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model.onnx' },
    # MODNet portrait matting: https://huggingface.co/Xenova/modnet (upstream: https://github.com/ZHKKKe/MODNet)
    @{ Effect = 'matte'; File = 'modnet_fp16.onnx'; Sha256 = '25F165DA9BFD30830A575F1F0490F1ACD995975CB349BC02F3D79332E1FE5CF6'
       Url = 'https://huggingface.co/Xenova/modnet/resolve/main/onnx/model_fp16.onnx' },
    @{ Effect = 'matte'; File = 'modnet_fp32.onnx'; Sha256 = '07C308CF0FC7E6E8B2065A12ED7FC07E1DE8FEBB7DC7839D7B7F15DD66584DF9'
       Url = 'https://huggingface.co/Xenova/modnet/resolve/main/onnx/model.onnx' }
)

foreach ($m in $models) {
    $dst = Join-Path $root "effects\$($m.Effect)\$($m.File)"
    if (-not (Test-Path $dst)) {
        Write-Host "Downloading $($m.Url)"
        Invoke-WebRequest $m.Url -OutFile $dst
    }
    $hash = (Get-FileHash $dst -Algorithm SHA256).Hash
    if ($hash -ne $m.Sha256) { Remove-Item $dst; throw "SHA-256 mismatch for $($m.File): $hash" }
    Write-Host "$($m.Effect)\$($m.File): $((Get-Item $dst).Length) bytes, hash ok"
}
