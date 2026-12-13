# Compatibility sweep

`tests/model_sweep.py` downloads public ONNX vision models (pinned to a commit), drafts each manifest
with `tools/inspect_model.py` **without hand edits**, and runs it through the plug-in's own code
(`bench_effect.exe`) on the CPU and on DirectML. These are test downloads, not bundled effects.

Results, 13 December 2026, RTX 3060 Ti, 1920×1080 frame, ONNX Runtime 1.24 (OnnxFX's own copy):

| Model | Licence | Kind | CPU | GPU | Output checked |
|---|---|---|---|---|---|
| MODNet (Xenova, fp32) | Apache-2.0 | portrait matte | 147 ms | 15 ms | clean matte |
| MODNet fp16 | Apache-2.0 | portrait matte | 161 ms | 14 ms | same as fp32 |
| MODNet uint8 (dynamic quantisation) | Apache-2.0 | portrait matte | 206 ms | 54 ms | runs, but the matte has holes: use fp32/fp16 |
| MiDaS v2.1 small | MIT | depth | 17 ms | 3 ms | correct relative depth |
| DPT SwinV2 tiny (MiDaS 3.1) | MIT | depth | 110 ms | 11 ms | correct |
| DPT LeViT (MiDaS 3.1) | MIT | depth | 46 ms | 4 ms | correct |
| FCN ResNet-50 (ONNX model zoo) | Apache-2.0 | 21-class segmentation | 769 ms | 63 ms | person/background correct |
| DeepLabV3 MobileNetV2, Coral uint8 QDQ | Apache-2.0 | 21-class segmentation | fails | fails | after `prepare_model.py float`: 17 / 5 ms, labels match the original on 99.9 % of pixels |
| DeepLabV3 257, int8 QDQ | Apache-2.0 | 21-class segmentation | 3 ms | fails | after `float`: 5 / 3 ms, labels match on 99.8 % |
| BiSeNet face parsing | MIT | 19-class face parts | 43 ms | 10 ms | runs; class names need filling in |
| Face parsing ResNet-18 | MIT | 19-class face parts | 50 ms | 12 ms | runs; output shape learnt by running the model once |
| LaMa inpainting (Carve export), two inputs | Apache-2.0 | object removal | 1.3 s | fails | after `prepare_model.py lower-rank` and `"input": {"mask": "mask"}`: 250 ms on the GPU, output equal to the CPU's; now the Remove effect |

23 of 26 runs worked as drafted; the 3 failures are the two QDQ files, which work after the `float`
repair. What the drafts cannot know: class names (the manifest lists `class 0`…), which class to
show by default, and mean/std when the download has no `preprocessor_config.json` (they ran with
0..1 input, which MODNet and the depth models tolerate). Check those before shipping a model.

Run it again:

    build\pyenv\Scripts\python -I tests\model_sweep.py --image frame.f32 --w 1920 --h 1080
