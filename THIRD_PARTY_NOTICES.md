# Third-party notices

OnnxFX itself is licensed under the Apache License 2.0 (see `LICENSE`). It uses the components below,
each under its own licence.

| Component | Version | Licence | In this repository | In a built bundle |
|---|---|---|---|---|
| [OpenFX](https://github.com/AcademySoftwareFoundation/openfx) headers | 1.4 | BSD-3-Clause | `third_party/openfx/include`, licence in `third_party/openfx/LICENSE.md` | compiled in |
| [ONNX Runtime](https://github.com/microsoft/onnxruntime) (DirectML build) | 1.24.4 | MIT | downloaded by `scripts/setup_deps.ps1` | `onnxfx_ort.dll` |
| [DirectML](https://www.nuget.org/packages/Microsoft.AI.DirectML) | 1.15.4 | Microsoft Software License Terms for DirectML | downloaded by `scripts/setup_deps.ps1` | `onnxfx_dml.dll` |
| [Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf), ONNX export by [onnx-community](https://huggingface.co/onnx-community/depth-anything-v2-small) | — | Apache-2.0 | downloaded by `scripts/get_models.ps1` | `effects/depth/*.onnx` |
| [MODNet](https://github.com/ZHKKKe/MODNet) portrait matting, ONNX export by [Xenova](https://huggingface.co/Xenova/modnet) | — | Apache-2.0 | downloaded by `scripts/get_models.ps1` | `effects/matte/*.onnx` |
| [MediaPipe selfie multiclass 256x256](https://ai.google.dev/edge/mediapipe/solutions/vision/image_segmenter#multiclass-model) (Google), ONNX conversion by [senty-au](https://huggingface.co/senty-au/selfie_multiclass_256x256-ONNX) | — | Apache-2.0 | downloaded by `scripts/get_models.ps1` | `effects/selfie/*.onnx` |
| [Informative Drawings](https://github.com/carolineec/informative-drawings), line-art and open-sketch styles, ONNX conversions by [rocca](https://huggingface.co/rocca/informative-drawings-line-art-onnx) and [backnotprop](https://huggingface.co/backnotprop/informative-drawings-image-to-opensketch-onnx) | — | MIT | downloaded by `scripts/get_models.ps1` | `effects/lineart/*.onnx` |
| [U²-Net](https://github.com/xuebinqin/U-2-Net) salient object detection, ONNX export by [rembg](https://github.com/danielgatis/rembg) (MIT), converted to float16 | — | Apache-2.0 | downloaded and converted by `scripts/get_models.ps1` | `effects/object/*.onnx` |
| [DexiNed](https://github.com/xavysp/DexiNed) edge detection, ONNX export by [OpenCV Zoo](https://huggingface.co/opencv/edge_detection_dexined), converted | — | MIT | downloaded and converted by `scripts/get_models.ps1` | `effects/edges/*.onnx` |
| Fast neural style (Mosaic, Candy, Rain Princess, Udnie, Pointillism) from the [ONNX Model Zoo](https://github.com/onnx/models/tree/main/validated/vision/style_transfer/fast_neural_style), trained with [pytorch/examples](https://github.com/pytorch/examples/tree/main/fast_neural_style) | — | BSD-3-Clause | downloaded and converted by `scripts/get_models.ps1` | `effects/style/*.onnx` |
| Sky segmentation by [xiongzhu666](https://github.com/xiongzhu666/Sky-Segmentation-and-Post-processing) (a U²-Net), ONNX copy by [Jianyuan Wang](https://huggingface.co/JianyuanWang/skyseg), converted to float16 | — | MIT | downloaded and converted by `scripts/get_models.ps1` | `effects/sky/*.onnx` |
| [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) realesr-general-x4v3, float ONNX export by [Qualcomm AI Hub](https://huggingface.co/qualcomm/Real-ESRGAN-General-x4v3), converted | — | BSD-3-Clause | downloaded and converted by `scripts/get_models.ps1` | `effects/upscale/*.onnx` |
| [SAM 2.1](https://github.com/facebookresearch/sam2) Hiera-Tiny (Meta) with its video memory modules, ONNX export by [square-zero-labs](https://huggingface.co/square-zero-labs/sam2.1-tiny-video-onnx) | 2.1 | Apache-2.0 | downloaded by `scripts/get_models.ps1` | `effects/track/sam2_*` |
| [BiRefNet lite](https://github.com/ZhengPeng7/BiRefNet), ONNX export by [onnx-community](https://huggingface.co/onnx-community/BiRefNet_lite-ONNX) | — | MIT | downloaded by `scripts/get_models.ps1` (not in the release) | `effects/object_hq/*.onnx` |
| [LaMa](https://github.com/advimman/lama) (big-lama), ONNX export by [Carve](https://huggingface.co/Carve/LaMa-ONNX) | — | Apache-2.0 | downloaded by `scripts/get_models.ps1`; in the release only as the separate Remove add-on zip; MatMuls rewritten by `tools/lower_rank.py` | `effects/remove/*.onnx` |

`scripts/setup_deps.ps1` copies the ONNX Runtime and DirectML licence texts to
`third_party/onnxruntime/licenses/`. The licence texts of the MIT and BSD models, with their copyright
lines, are in `third_party/model-licenses/`. Any binary release of OnnxFX must include those texts, the
OpenFX licence, and the ONNX Runtime and DirectML third-party notices from their NuGet packages.

Depth Anything V2: Yang et al., *Depth Anything V2*, 2024. MODNet: Ke et al., *MODNet: Real-Time
Trimap-Free Portrait Matting via Objective Decomposition*, AAAI 2022. Only the Small model is Apache-2.0; the
Base, Large and Giant models are CC-BY-NC-4.0 and are not used by OnnxFX. Informative Drawings: Chan et
al., *Learning to generate line drawings that convey geometry and semantics*, CVPR 2022. U²-Net: Qin et
al., *U²-Net: Going Deeper with Nested U-Structure for Salient Object Detection*, Pattern Recognition 2020.
DexiNed: Soria et al., *Dense Extreme Inception Network for Edge Detection*, Pattern Recognition 2023.
Fast neural style: Johnson et al., *Perceptual Losses for Real-Time Style Transfer and Super-Resolution*,
ECCV 2016. LaMa: Suvorov et al., *Resolution-robust Large Mask Inpainting with Fourier Convolutions*, WACV 2022. BiRefNet: Zheng et al., *Bilateral Reference for High-Resolution Dichotomous Image
Segmentation*, CAAI AIR 2024. Real-ESRGAN: Wang et al., *Real-ESRGAN: Training Real-World Blind Super-Resolution
with Pure Synthetic Data*, ICCV Workshops 2021. SAM 2: Ravi et al., *SAM 2: Segment Anything in Images and
Videos*, ICLR 2025.
