# Effect manifests

Each OnnxFX effect is a folder with a `manifest.json` and the model file(s) it names. The plug-in
reads every manifest when the host scans plug-ins, and each valid one becomes its own effect. There
is no model-specific code in the plug-in.

## Where effects are found

1. `OnnxFX.ofx.bundle\Contents\Resources\effects\<folder>\`, the effects shipped with the plug-in.
2. `%APPDATA%\OnnxFX\effects\<folder>\`, your own effects.

If two manifests use the same `id`, the first one found wins and the other is skipped. Every
skipped folder is listed, with the reason, in `%TEMP%\OnnxFX\onnxfx.log`.

> Hosts cache their plug-in list. DaVinci Resolve 20.1 rescans when the plug-in binary changes;
> whether it notices a new folder in `%APPDATA%` without that is **not tested yet**.

## Start from a draft

`tools/inspect_model.py` reads an ONNX file and drafts the manifest: input size and layout, type,
a Hugging Face `preprocessor_config.json` next to the model if there is one, and what the output
looks like (a matte, a depth map, an RGB image or class scores). It marks every guess and refuses
models OnnxFX cannot feed.

```powershell
python tools\inspect_model.py C:\Downloads\model.onnx --write "$env:APPDATA\OnnxFX\effects\my-effect"
```

## Example

The person matte that ships with OnnxFX ([effects/matte/manifest.json](../effects/matte/manifest.json)):

```json
{
  "id": "matte",
  "label": "OnnxFX Person Matte",
  "description": "Separates people from the background (MODNet portrait matting).",
  "license": "Apache-2.0",
  "source": "https://huggingface.co/Xenova/modnet",
  "model": { "gpu": "modnet_fp16.onnx", "cpu": "modnet_fp32.onnx" },
  "input": {
    "resize": { "short_side": 512, "multiple_of": 32 },
    "mean": [0.5, 0.5, 0.5],
    "std": [0.5, 0.5, 0.5]
  },
  "output": { "channels": 1, "normalize": "clamp", "view": "alpha" }
}
```

A segmentation effect picks one class from the model's output. `config.json` here is the
model's own Hugging Face config, copied into the folder:

```json
"output": { "classes": "config.json", "class": "person", "view": "alpha" }
```

## Fields

| Field | Required | Meaning |
|---|---|---|
| `id` | yes | 1–48 characters of `a-z`, `0-9`, `_`, `-`. The OpenFX plug-in id becomes `com.onnxfx.<id>`. Don't change it once projects use the effect. |
| `label` | yes | Name shown in the host's effect list. |
| `group` | no | Folder in the host's effect list. Default `OnnxFX`. |
| `description`, `license`, `source` | no | Shown to people; not used by the plug-in. Please fill them in. |
| `model` | yes | A file name, or `{ "gpu": "...", "cpu": "..." }` to use, say, fp16 on the GPU and fp32 on the CPU. Files must be inside the effect folder. |
| `input.resize` | yes | One of `{ "short_side": N }`, `{ "width": W, "height": H }` or `{ "native": true }` (the frame's own size). Add `"multiple_of": K` if the model needs sides divisible by K. |
| `input.mean`, `input.std` | no | Per-channel normalisation: the model sees `(pixel - mean) / std`. Default `[0,0,0]` and `[1,1,1]`. |
| `input.range` | no | `1` (pixels 0..1, default) or `255` (pixels 0..255, before mean/std: for models that expect `mean: [123.675, 116.28, 103.53]`, or uint8 input). |
| `input.channel_order` | no | `rgb` (default) or `bgr` (OpenCV and Caffe models). |
| `input.dims` | no | Names of the model's symbolic batch, height and width dimensions, default `batch_size`, `height`, `width`. OnnxFX pins them to the real size, which makes DirectML much faster. Use `""` for a dimension that is already fixed, or `null` to skip pinning. |
| `input.layout`, `output.layout` | no | `nchw` (default) or `nhwc` for channels-last tensors. |
| `output.channels` | no | `1` (a single map such as depth or a matte) or `3` (an RGB image). Default `1`. |
| `output.normalize` | no | `minmax` (stretch each frame to 0..1), `clamp` (cut to 0..1), `sigmoid` (for models that output logits, such as most binary segmentation models) or `none`. Default `none`. |
| `output.classes` | no | For segmentation models whose output has one score plane per class: a list of class names in output order, or the name of a Hugging Face `config.json` in the folder whose `id2label` gives them. The effect gets a **Class** control and shows the chosen class's probability (softmax over all classes, 0 to 1). Not combined with `channels` or `normalize`. 2 to 1000 classes. |
| `output.class` | no | With `classes`: the class selected by default, by name. Default: the first. |
| `output.name`, `output.index` | no | Which output to use when the model has several: by name, or by number from 0. Default: the first. |
| `output.scale`, `output.offset` | no | The output becomes `raw * scale + offset` before `normalize`. For a model that outputs -1..1 (tanh) use `0.5` and `0.5`; for 0..255 use `scale: 0.00392157`. Not used with `classes`. |
| `output.channel_order` | no | `rgb` (default) or `bgr`, for 3-channel outputs. |
| `output.view` | no | For 1-channel and class effects, the default of the effect's **Output** control: `grey` or `alpha` (the source, cut out by the result). Default `grey`. |

## What a model must look like

- One input, shape `[batch, 3, height, width]` or `[3, height, width]` (or channels last with
  `"layout": "nhwc"`). Type float32, float16, float64, uint8 or int8: OnnxFX converts. For uint8
  input set `"range": 255`.
- If the input has a fixed height and width, OnnxFX uses that size whatever `resize` says, and logs it.
- Any number of outputs; the one used is the first, or the one `output.name` / `output.index`
  picks. Its shape ends in `[height, width]` for 1 channel, `[3, height, width]` for RGB, or
  `[classes, height, width]` for class scores (logits). Type float32, float16, float64 or an
  integer type (a label map, for example). The output may be smaller than the input; it is
  resized to the frame.
- A model with two or more inputs is refused with a message that lists them.
- Channels first (NCHW) by default. For channels-last models (NHWC, common in TensorFlow
  conversions) set `"layout": "nhwc"` on `input`, `output` or both.
- Opset supported by ONNX Runtime 1.24, and by DirectML for the GPU path. If the GPU session fails,
  the effect falls back to the CPU and logs why.

`tests/compat_test.py` runs tiny models with each of these shapes and types through the plug-in's
code on the CPU and the GPU.

Check a new effect before opening a host:

```powershell
.\build\Release\manifest_test.exe "$env:APPDATA\OnnxFX\effects"
.\build\Release\bench_effect.exe --dir build\bundle\OnnxFX.ofx.bundle\Contents\Win64 --effect "$env:APPDATA\OnnxFX\effects\<folder>" --image frame.f32 --w 1920 --h 1080
```

`python tools\image_io.py to-raw photo.jpg frame.f32 1920` makes the raw test frame and prints its size.

## Licences

Only add models whose licence allows your use. Many popular vision models are non-commercial
(for example Depth Anything V2 Base and Large). Put the licence in the manifest.
