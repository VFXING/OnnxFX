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
| `adobe_slot` | no | `1` to `4`: show this effect in After Effects and Premiere Pro as **OnnxFX Custom N**. Those hosts only offer effects declared when the plug-in was built, so user models borrow one of four fixed slots. The slot keeps its name and the same controls (Class / style, Output, Input colour, Temporal smoothing) whatever model fills it, so saved projects keep working when you swap the model. Its About box names the model. If two manifests claim one slot, the first found wins and the log says so. |
| `description`, `license`, `source` | no | Shown to people; not used by the plug-in. Please fill them in. |
| `model` | yes, or `variants` | A file name, or `{ "gpu": "...", "cpu": "..." }` to use, say, fp16 on the GPU and fp32 on the CPU. Files must be inside the effect folder. |
| `variants` | no | Several models behind one effect, picked with a popup: `{ "label": "Style", "default": "Candy", "models": [ { "name": "Mosaic", "model": "mosaic.onnx" }, { "name": "Candy", "model": "candy.onnx" } ] }`. 2 to 100 models; each `model` is written like the top-level one. They share `input` and `output`, so they must take and give the same kind of tensors (different weights, same job). A variant may add `"divide": N` to use its own `input.resize.divide` (Upscale uses one model at two factors this way). Not combined with `model` or `output.classes`. `label` defaults to `Style`, `default` to the first. |
| `input.resize` | yes | One of `{ "short_side": N }`, `{ "width": W, "height": H }`, `{ "native": true }` (the frame's own size) or `{ "divide": N }` (the frame's size divided by N, for an upscaler whose output is N times its input: the result comes back at the frame's size). Add `"multiple_of": K` if the model needs sides divisible by K. |
| `input.mean`, `input.std` | no | Per-channel normalisation: the model sees `(pixel - mean) / std`. Default `[0,0,0]` and `[1,1,1]`. One number (`[0.5]`) is used for every channel. |
| `input.range` | no | `1` (pixels 0..1, default) or `255` (pixels 0..255, before mean/std: for models that expect `mean: [123.675, 116.28, 103.53]`, or uint8 input). |
| `input.channel_order` | no | `rgb` (default) or `bgr` (OpenCV and Caffe models). |
| `input.mask` | no | Name of a second model input, for inpainting models (two inputs: image and mask). It gets 1 where the layer is not fully opaque and 0 elsewhere, at the model's size and layout. The effect then keeps the layer's opaque pixels and fills the rest from the model's RGB output (`output.channels` must be 3); its alpha is 1. In After Effects, a Subtract mask on the layer makes the hole. |
| `input.channels` | no | `3` (colour, default) or `1` for grey models: the model gets luma, `0.299 R + 0.587 G + 0.114 B` (what OpenCV's `cvtColor` gives). |
| `input.dims` | no | Names of the model's symbolic batch, height and width dimensions, default `batch_size`, `height`, `width`. OnnxFX pins them to the real size, which makes DirectML much faster. Use `""` for a dimension that is already fixed, or `null` to skip pinning. |
| `input.layout`, `output.layout` | no | `nchw` (default) or `nhwc` for channels-last tensors. |
| `output.channels` | no | `1` (a single map such as depth or a matte) or `3` (an RGB image). Default `1`. |
| `output.normalize` | no | `minmax` (stretch each frame to 0..1), `clamp` (cut to 0..1), `sigmoid` (for models that output logits, such as most binary segmentation models) or `none`. Default `none`. |
| `output.classes` | no | For segmentation models whose output has one score plane per class: a list of class names in output order, or the name of a Hugging Face `config.json` in the folder whose `id2label` gives them. The effect gets a **Class** control and shows the chosen class's probability (softmax over all classes, 0 to 1). Not combined with `channels` or `normalize`. 2 to 1000 classes. |
| `output.class` | no | With `classes`: the class selected by default, by name. Default: the first. |
| `output.name`, `output.index` | no | Which output to use when the model has several: by name, or by number from 0. Default: the first. |
| `output.scale`, `output.offset` | no | The output becomes `raw * scale + offset` before `normalize`. For a model that outputs -1..1 (tanh) use `0.5` and `0.5`; for 0..255 use `scale: 0.00392157`. Not used with `classes`. |
| `output.channel_order` | no | `rgb` (default) or `bgr`, for 3-channel outputs. |
| `pipeline` | no | A built-in multi-model effect instead of one image-to-image model. Only `{ "kind": "sam2_video", "files": { "mask_decoder": ..., "memory_encoder": ..., "memory_attention": ..., "pointer_tpos": ..., "constants": ... } }` exists: the Track Matte tracker, with `model` as its image encoder (see `effects/track/manifest.json`). Not combined with `variants`. |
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

## Fixing a model that does not fit

Tools in `tools/` repair common problems; `tools/inspect_model.py` says which one a model needs. `tools/prepare_model.py in.onnx out.onnx step,step,...`
runs them in order, and `scripts/get_models.ps1` uses it for the bundled effects.

| Problem | Step | What it does |
|---|---|---|
| Fixed input size (224×224, 640×480...) on a network that would work at any size | `dynamic` (`tools/make_dynamic.py`) | Makes height and width free. `make_dynamic.py` alone also runs the result at another size and says whether the output follows. Models with fixed reshapes or fully connected layers fail that check: keep them at their size. |
| Slow on the GPU, file too big | `fp16` (`tools/convert_fp16.py`) | Float16 weights and maths, float32 input and output. Usually 1.5–2× faster on DirectML. Compare with the float32 model in `bench_effect.exe` (`--out`). |
| `fp16` gives an invalid graph (a graph output also used inside the model) | `fp16-io` | Float16 inputs and outputs too; OnnxFX converts them. |
| Works on the GPU but fails on the CPU in a `DequantizeLinear` node | `dequantize` (`tools/dequantize_weights.py`) | Stores int8 weights back as float (per tensor, per channel or blocked). Same results; the file grows, so follow with `fp16`. |
| A quantized (QDQ, int8/uint8) model fails to open: `two nodes with same node name` | `float` | `dequantize`, then removes the quantization of activations (QuantizeLinear → Reshape/Concat/Resize… → DequantizeLinear). A float32 model that opens everywhere; in tests it picked the same class as the quantized model on 99.8 % of pixels. The ONNX Runtime 1.24 that OnnxFX ships (the last DirectML build) refuses many QDQ files that newer versions open. |
| Two nodes share a name | `names` | Renames the repeats. |
| Fails on DirectML in a `MatMul` with "The parameter is incorrect" (a 2-D matrix times a 5-D tensor, as in LaMa) | `lower-rank` (`tools/lower_rank.py`) | Flattens the big side to 3-D, multiplies, reshapes back: identical results. |

Example, as used for the Edges effect: `dequantize,fp16-io,dynamic`.

## Licences

Only add models whose licence allows your use. Many popular vision models are non-commercial
(for example Depth Anything V2 Base and Large). Put the licence in the manifest.
