# Models tried and not shipped

Candidates tested for bundled effects and left out, with the reason, so they are not tried again
without a new idea. Speeds are on an RTX 3060 Ti with DirectML, 1080p frames, December 2026.

| Model | Licence | Result | Why it is not shipped |
|---|---|---|---|
| BiRefNet lite (onnx-community fp16) | MIT | Fine subject mattes | ~2 s per frame on DirectML (4.2 s in fp32). Every node runs on the GPU; onnxsim cut the graph from 16,446 to 4,042 nodes with no speed-up. Kept as the optional Object Matte HQ download. |
| SCUNet real-PSNR denoiser ([Heliosoph ONNX](https://huggingface.co/Heliosoph/scunet-onnx)) | Apache-2.0 | Runs at sides divisible by 64 | ~20 s per frame at 1024×576: its Swin attention runs very badly on DirectML. At 1920×1088 DirectML fails. |
| NAFNet SIDD width-64 denoiser ([Qualcomm AI Hub ONNX](https://huggingface.co/qualcomm/NAFNet-DeNoise)) | MIT | Runs at any size divisible by 16 after `make_dynamic` and `fp16` | ~0.5 s per frame, 233 MB, and it smooths away real detail (hair, stubble, thin poles) along with the grain: PSNR 34.0 → 40.4 dB on light synthetic grain, but the picture looks waxy. Frame by frame, with no temporal model. |
| U²-Net small (`u2netp`, rembg) | Apache-2.0 | 10 ms per frame | The full U²-Net in float16 is about as fast (11 ms) with cleaner edges. |
| Fast neural style in float16 | BSD-3-Clause | — | `onnxconverter-common` produces an invalid graph for these opset-9 files; the float32 models are small (6.6 MB) and fast enough. |
| Video Depth Anything Small ([TheoreticallyTim ONNX](https://huggingface.co/TheoreticallyTim/theoreticallypose-vda): encoder + 32-frame temporal head) | Apache-2.0 | Correct depth, a little crisper than Depth Anything V2. Encoder 53 ms per frame, head 2.2 s per 32-frame window on DirectML | Tested as 32-frame windows every 24 frames, normalised per window and cross-faded (order-independent). Against Depth with *Strong* smoothing, on 80 frames each: frame-to-frame change 0.0113 vs 0.0114 (moving camera) and 0.0018 vs 0.0028 (near-static shot); brightness jumps 0.0070 vs 0.0114 and 0.0138 vs 0.0085 (worse: steps where windows change). About 145 ms per frame on export, 3–7 s for a cold scrub, ~0.5 GB of features per window, and a new multi-frame engine path. Not worth it yet; worth another look with normalisation carried across windows. |
| IS-Net (DIS) | — | not tested | DIS5K dataset terms, and the onnx-community copy is tagged AGPL. |
| Sky segmentation (xiongzhu666) from Baidu Pan | MIT | — | Not a reproducible download; the same file is on Hugging Face (JianyuanWang/skyseg), which is what Sky Matte uses. |
