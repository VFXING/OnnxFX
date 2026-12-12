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

`scripts/setup_deps.ps1` copies the ONNX Runtime and DirectML licence texts to
`third_party/onnxruntime/licenses/`. Any binary release of OnnxFX must include those texts, the
OpenFX licence, and the ONNX Runtime and DirectML third-party notices from their NuGet packages.

Depth Anything V2: Yang et al., *Depth Anything V2*, 2024. MODNet: Ke et al., *MODNet: Real-Time
Trimap-Free Portrait Matting via Objective Decomposition*, AAAI 2022. Only the Small model is Apache-2.0; the
Base, Large and Giant models are CC-BY-NC-4.0 and are not used by OnnxFX.
