# Downloads the model files for the bundled effects into effects/<name>/, next to each manifest.
# Every file is checked against a known SHA-256 hash. All models here are Apache-2.0, MIT or BSD-3-Clause.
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
       Url = 'https://huggingface.co/Xenova/modnet/resolve/main/onnx/model.onnx' },
    # Google MediaPipe selfie multiclass 256x256 (Apache-2.0), ONNX conversion pinned to commit 6db8421:
    # https://huggingface.co/senty-au/selfie_multiclass_256x256-ONNX
    @{ Effect = 'selfie'; File = 'selfie_multiclass_256.onnx'; Sha256 = '35EC1ECD9EE7F85073C99C00020B7F6751B69506EEACF683BC8665F6117F85B0'
       Url = 'https://huggingface.co/senty-au/selfie_multiclass_256x256-ONNX/resolve/6db8421a7150ac20558f2c24675078eb3a1a04d0/onnx/model.onnx' },
    # BiRefNet lite (MIT), ONNX conversion pinned to commit de15b22: https://huggingface.co/onnx-community/BiRefNet_lite-ONNX
    # (upstream: https://github.com/ZhengPeng7/BiRefNet)
    @{ Effect = 'object_hq'; File = 'birefnet_lite_fp16.onnx'; Sha256 = 'D39B897CEB16AE654C1731F3DBA0CF9B368D9CAE74B5A57459B455CC8BFEC402'
       Url = 'https://huggingface.co/onnx-community/BiRefNet_lite-ONNX/resolve/de15b22ba131738a16dff04aab8bdf8dc32e3ac1/onnx/model_fp16.onnx' },
    # Informative Drawings, line-art style (MIT, https://github.com/carolineec/informative-drawings),
    # ONNX conversion pinned to commit d38eccb: https://huggingface.co/rocca/informative-drawings-line-art-onnx
    @{ Effect = 'lineart'; File = 'informative_drawings_lineart.onnx'; Sha256 = '1FEF40B8F7126D827E30FBEBCCF95AE9B0B391795DF926BF9366A821BAD4F498'
       Url = 'https://huggingface.co/rocca/informative-drawings-line-art-onnx/resolve/d38eccbd448cdcd228fb81d708506e5e60b41ccb/model.onnx' },
    # Informative Drawings, open-sketch style (MIT), ONNX conversion pinned to commit b18595c:
    # https://huggingface.co/backnotprop/informative-drawings-image-to-opensketch-onnx
    @{ Effect = 'lineart'; File = 'informative_drawings_opensketch.onnx'; Sha256 = '4ED7A5C28AADF8655FBBAFE0ED5340BE2BEAB9AD1BAA84894BBABEB5D5C9BB4B'
       Url = 'https://huggingface.co/backnotprop/informative-drawings-image-to-opensketch-onnx/resolve/b18595c10a34b8aa5f9a699029a6016602a1be0e/model.onnx' },

    # Models below are downloaded into build\models and then prepared by tools\prepare_model.py
    # (Steps, in order) into the effect folder as Out.
    # LaMa inpainting (Apache-2.0, https://github.com/advimman/lama), ONNX export by Carve (Apache-2.0) pinned to
    # commit c3c0c9e: https://huggingface.co/Carve/LaMa-ONNX. lower-rank rewrites its 5-D MatMuls, which DirectML
    # cannot run. 208 MB: not in the release; Remove appears once this file is there.
    @{ Effect = 'remove'; File = 'lama_fp32.onnx'; Sha256 = '1FAEF5301D78DB7DDA502FE59966957EC4B79DD64E16F03ED96913C7A4EB68D6'
       Url = 'https://huggingface.co/Carve/LaMa-ONNX/resolve/c3c0c9e468934d62e79c329e35d82dd09ff8c444/lama_fp32.onnx'; Steps = 'lower-rank'; Out = 'lama_dml.onnx' },
    # U2-Net salient objects (Apache-2.0, https://github.com/xuebinqin/U-2-Net), ONNX from rembg (MIT).
    @{ Effect = 'object'; File = 'u2net.onnx'; Sha256 = '8D10D2F3BB75AE3B6D527C77944FC5E7DCD94B29809D47A739A7A728A912B491'
       Url = 'https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net.onnx'; Steps = 'fp16'; Out = 'u2net_fp16.onnx' },
    # DexiNed edges (MIT, https://github.com/xavysp/DexiNed), OpenCV Zoo export pinned to commit 01a752e:
    # https://huggingface.co/opencv/edge_detection_dexined. Its int8 weights fail on the CPU, so they
    # are turned back into float, then float16; it is fixed at 640x480, so it is made size-free.
    @{ Effect = 'edges'; File = 'dexined_2024sep.onnx'; Sha256 = 'A50D01DC8481549C7DEDB9EB3E0123B810A016520DF75E4669A504609982CDD0'
       Url = 'https://huggingface.co/opencv/edge_detection_dexined/resolve/01a752eb4006688376e576dc24941c54608f6dd0/edge_detection_dexined_2024sep.onnx'
       Steps = 'dequantize,fp16-io,dynamic'; Out = 'dexined_fp16.onnx' },
    # Sky segmentation, a U2-Net trained by xiongzhu666 (MIT, https://github.com/xiongzhu666/Sky-Segmentation-and-Post-processing),
    # ONNX copy pinned to commit 3ba8c6d: https://huggingface.co/JianyuanWang/skyseg
    @{ Effect = 'sky'; File = 'skyseg.onnx'; Sha256 = 'AB9C34C64C3D821220A2886A4A06DA4642FFA14D5B30E8D5339056A089AA1D39'
       Url = 'https://huggingface.co/JianyuanWang/skyseg/resolve/3ba8c6df1d9ba9ff26f637c7ba9568ac11a9aa7f/skyseg.onnx'
       Steps = 'fp16'; Out = 'skyseg_fp16.onnx' },
    # Real-ESRGAN realesr-general-x4v3 (BSD-3-Clause, https://github.com/xinntao/Real-ESRGAN), float ONNX export by
    # Qualcomm AI Hub release v0.68.0 (https://huggingface.co/qualcomm/Real-ESRGAN-General-x4v3). A zip; the model
    # inside keeps its weights in a .data file next to it. Fixed at 128x128, so made size-free.
    @{ Effect = 'upscale'; File = 'real_esrgan_general_x4v3-onnx-float.zip'; Sha256 = 'B9201FD659B77335FCD746BDE63D30A989C86A6F479744127A7678DF806682C5'
       Url = 'https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/real_esrgan_general_x4v3/releases/v0.68.0/real_esrgan_general_x4v3-onnx-float.zip'
       Zip = 'real_esrgan_general_x4v3-onnx-float\real_esrgan_general_x4v3_onnx\real_esrgan_general_x4v3.onnx'
       Steps = 'fp16,dynamic'; Out = 'realesr_general_x4v3_fp16.onnx' },
    @{ Effect = 'upscale'; File = 'real_esrgan_general_x4v3-onnx-float.zip'; Sha256 = 'B9201FD659B77335FCD746BDE63D30A989C86A6F479744127A7678DF806682C5'
       Url = 'https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/real_esrgan_general_x4v3/releases/v0.68.0/real_esrgan_general_x4v3-onnx-float.zip'
       Zip = 'real_esrgan_general_x4v3-onnx-float\real_esrgan_general_x4v3_onnx\real_esrgan_general_x4v3.onnx'
       Steps = 'dynamic'; Out = 'realesr_general_x4v3_fp32.onnx' }
)
# Fast neural style (BSD-3-Clause, https://github.com/onnx/models/tree/main/validated/vision/style_transfer/fast_neural_style),
# copies on https://huggingface.co/onnxmodelzoo pinned by commit. Fixed at 224x224, so made size-free.
foreach ($s in @(@('mosaic', '9a267ba8540fba8fb12bc78f3770e0fd9c923c56', 'FA646DEDADE881243F8D5A2CEB7DE2B93675B21FC24F7482894AC4851A9A0A47'),
                 @('candy', 'f24fcf558bd4564360f41cf3b5321975a33f962f', '9D11A3529D1E547DA6AE07201D93484DBAB2EC0A3614535752C8F40F0FE2968A'),
                 @('rain-princess', '205625e4c00565b6c0946814de6165116b271e58', '4162912E6F75FEDEF6F810AE989B9E10D3D5D43308DAB34B027C850CF255E152'),
                 @('udnie', 'ab74109f694dc8117f5e39a8571ac53bf83618f6', '8656B6CE7DEC8F22EE13C2D557D6B67BD6F550DDE88D0F2E7C9972AEB765CC0D'),
                 @('pointilism', 'd9c3c80c36d238db4155f3029f996ce62b3c101f', '5EE2B8D4D6BC60A777F54E0FE96A1B717360A004B79D56C67390D4A975B14D98'))) {
    $models += @{ Effect = 'style'; File = "$($s[0])-9.onnx"; Sha256 = $s[2]; Steps = 'dynamic'; Out = "style_$($s[0]).onnx"
                  Url = "https://huggingface.co/onnxmodelzoo/$($s[0])-9/resolve/$($s[1])/$($s[0])-9.onnx" }
}

# SAM 2.1 Hiera-Tiny with its video memory modules (Apache-2.0, https://github.com/facebookresearch/sam2), ONNX export
# by square-zero-labs, pinned by commit: https://huggingface.co/square-zero-labs/sam2.1-tiny-video-onnx
$sam2 = 'https://huggingface.co/square-zero-labs/sam2.1-tiny-video-onnx/resolve/3b2984dd865f6e9d2cc6aed0be6a5a5c2eb352ce'
foreach ($s in @(@('vision_encoder', 'onnx/vision_encoder.onnx', 'AA7A8542942F042E235A993A1AB0CCF5F049918500577802A7F10EC1B39BB873'),
                 @('mask_decoder', 'onnx/mask_decoder.onnx', '0461896DE3DB00936FE1643506F129D71CB6D5D2AE15754811756B7EA1B070C6'),
                 @('memory_encoder', 'onnx/memory_encoder.onnx', '580D246C109DE88838F600BA7C1C0D03D1FE267F7641B06F8C88C5F0DC5834CD'),
                 @('memory_attention', 'onnx/memory_attention.onnx', '791E648CE8F5EF91AD00BA06E83066FF261AE5A645F0B042B4F46A89FD054BAF'),
                 @('pointer_tpos', 'onnx/pointer_tpos.onnx', '7E71DF1D75DBA09BC18DD4AE745C2A2CCEEBDD14D84EADEA2FE65D0205F101FC'))) {
    $models += @{ Effect = 'track'; File = "sam2_$($s[0]).onnx"; Sha256 = $s[2]; Url = "$sam2/$($s[1])" }
}
$models += @{ Effect = 'track'; File = 'sam2_constants.json'; Sha256 = '172EDC70E892AAB0AEF6CAEDF97B8E4091FBF6C5D26DAC5FD9EA69D093D927D3'
              Url = "$sam2/constants.json" }

# Python for the preparation steps: build\pyenv if it exists, else python on PATH.
# Needs: pip install onnx onnxconverter-common numpy
$py = Join-Path $root 'build\pyenv\Scripts\python.exe'
if (-not (Test-Path $py)) { $py = 'python' }

foreach ($m in $models) {
    $dst = Join-Path $root "effects\$($m.Effect)\$($m.File)"
    if ($m.Steps) {
        $final = Join-Path $root "effects\$($m.Effect)\$($m.Out)"
        if (Test-Path $final) { Write-Host "$($m.Effect)\$($m.Out): present"; continue }
        $dst = Join-Path $root "build\models\$($m.File)"
    }
    New-Item -ItemType Directory -Force (Split-Path $dst) | Out-Null
    if (-not (Test-Path $dst)) {
        Write-Host "Downloading $($m.Url)"
        Invoke-WebRequest $m.Url -OutFile $dst
    }
    $hash = (Get-FileHash $dst -Algorithm SHA256).Hash
    if ($hash -ne $m.Sha256) { Remove-Item $dst; throw "SHA-256 mismatch for $($m.File): $hash" }
    Write-Host "$($m.Effect)\$($m.File): $((Get-Item $dst).Length) bytes, hash ok"
    if ($m.Zip) {   # a zip with the model inside: unpack it next to the download, prepare the inner file
        $unpacked = Join-Path $root "build\models\$([IO.Path]::GetFileNameWithoutExtension($m.File))"
        if (-not (Test-Path (Join-Path $unpacked $m.Zip))) { Expand-Archive -Force $dst $unpacked }
        $dst = Join-Path $unpacked $m.Zip
    }
    if ($m.Steps) {
        New-Item -ItemType Directory -Force (Split-Path $final) | Out-Null
        & $py -I (Join-Path $root 'tools\prepare_model.py') $dst $final $m.Steps
        if ($LASTEXITCODE -or -not (Test-Path $final)) { throw "preparing $($m.File) failed (pip install onnx onnxconverter-common numpy)" }
    }
}
