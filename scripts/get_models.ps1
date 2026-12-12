# Downloads Depth Anything V2 Small (Apache-2.0) ONNX exports from Hugging Face into models/.
# Source: https://huggingface.co/onnx-community/depth-anything-v2-small  (upstream: depth-anything/Depth-Anything-V2-Small-hf)
$ErrorActionPreference = 'Stop'
$models = Join-Path (Split-Path $PSScriptRoot -Parent) 'models'
New-Item -ItemType Directory -Force $models | Out-Null
$base = 'https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx'
@{ 'model.onnx' = 'depth_v2_small_fp32.onnx'; 'model_fp16.onnx' = 'depth_v2_small_fp16.onnx' }.GetEnumerator() | ForEach-Object {
    $dst = Join-Path $models $_.Value
    if (-not (Test-Path $dst)) { Invoke-WebRequest "$base/$($_.Key)" -OutFile $dst }
    Write-Host "$($_.Value): $((Get-Item $dst).Length) bytes"
}
