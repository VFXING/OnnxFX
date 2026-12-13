# Host notes

What we learned running ONNX Runtime inside video hosts. Every item says what was tested and when.
Unless noted, the host is DaVinci Resolve 20.1.0.20 (free) on Windows 11 with an RTX 3060 Ti,
tested on 12 December 2026.

## DaVinci Resolve

### `kOfxActionCreateInstance` must return `kOfxStatOK`

Returning `kOfxStatReplyDefault` (which the OpenFX spec allows for actions a plug-in does not handle)
makes Resolve show *"OFX Plugin [...] is not available"* in the Inspector, and the effect never
renders. Return `kOfxStatOK` for `kOfxActionCreateInstance` and `kOfxActionDestroyInstance`.

### Resolve loads its own AI libraries before any plug-in

From Resolve's program folder, already in the process when the first OpenFX render happens:

| Library | File version |
|---|---|
| `onnxruntime.dll` | 1.13 (file version 1.13.22.1021) |
| `DirectML.dll` | 1.12.0 |
| `MSVCP140.dll` | 14.40.33810 |

For comparison, After Effects 2027 ships ONNX Runtime 1.24.6 (seen in its install folder, not
tested in-process).

### Image layout

Resolve hands the plug-in float RGBA with rows bottom-up (OpenFX convention). Most models want
top-down rows, so flip when building the input tensor and when writing the result.

### Neighbouring frames on clips with another frame rate

Temporal smoothing asks for the frames around the one being rendered (`GetFramesNeeded`, then
`clipGetImage` at t-2 .. t+2). Measured in Resolve 20.1 with a 59.94 fps clip on a 25 fps timeline:
the image Resolve returns for t+1 is not the frame it renders at t+1. Compared by 8x8 luma
fingerprints over 103 exported frames, the fetch for t+2 matched the frame rendered at t+1, and t+1
mostly matched t itself: the offsets are applied in the clip's own frames (1/60 s), not timeline
frames, although the clip reports 25 fps and a 25 fps frame range. With a 25 fps clip on the same
timeline every neighbour matched, and an export ran the model 0.99 times per frame.

So OnnxFX does not assume that a time identifies a picture: cached results are keyed by effect
instance and time but used only if a 48x48 thumbnail of the source still matches (mean luma
difference at most 0.003, largest at most 0.03). An exact hash of the model input was tried first
and missed even when the frame was right, because the returned pixels differed slightly.

### Render flags

Resolve 20.1 sets none of `kOfxImageEffectPropSequentialRenderStatus`,
`kOfxImageEffectPropInteractiveRenderStatus` and `kOfxImageEffectPropRenderQualityDraft` in the
render action, so an effect cannot tell playback from export.

### Plug-in cache

Resolve records scan results in
`%APPDATA%\Blackmagic Design\DaVinci Resolve\Support\OFXPluginCacheV2.xml`. `status="0"` means the
binary loaded and described itself without errors.

### Fast development loop

Setting `OFX_PLUGIN_PATH` to the build folder before starting Resolve makes it load the plug-in from
there, so no administrator install is needed while developing. Resolve locks the `.ofx` and its DLLs
while running; close it before rebuilding.

## ONNX Runtime isolation

### Never link `onnxruntime.lib`

Linking adds an import of `onnxruntime.dll` by name. Windows resolves it to whatever module of that
name is already in the process, which inside Resolve is version 1.13. OnnxFX loads its copy with
`LoadLibraryExW(full path, LOAD_WITH_ALTERED_SEARCH_PATH)` and gets the API with
`GetProcAddress("OrtGetApiBase")`.

The DLL is also renamed to `onnxfx_ort.dll`. In a control test, loading an un-renamed copy by full
path also worked next to the host's 1.13, so the rename is a second safety net, not the fix.

### Do not touch ONNX Runtime during the plug-in scan

Hosts load and describe every plug-in at startup. Loading a 17 MB runtime there slows every
launch and turns a runtime problem into a "plug-in failed to load" problem. OnnxFX loads it on the
first render.

### Static C++ runtime

The plug-in's own code uses the static CRT (`/MT`). Resolve has its own `MSVCP140.dll` (14.40) loaded,
older than the system copy. A plug-in built against a newer dynamic CRT would run against that older
one.

## DirectML isolation

### The problem

ONNX Runtime's DirectML build imports one function from `DirectML.dll`: `DMLCreateDevice1`, by
ordinal 2, through a delay-load. It is called only when ONNX Runtime creates the GPU device itself.
Inside Resolve, a module named `DirectML.dll` (Resolve's 1.12) is already loaded, so the delay-load
binds to it, whatever copy the plug-in ships.

`bench_effect.exe` reproduces this by loading Resolve's `onnxruntime.dll` and `DirectML.dll` first.
With ONNX Runtime creating the device, session creation failed:

```
AbiCustomRegistry.cpp(519) ... 80070057 The parameter is incorrect.
```

The same path happened to work in one earlier Resolve session, which is what makes it dangerous.

### The fix

1. Ship DirectML under a private name, `onnxfx_dml.dll`, and load it by full path.
2. Create a D3D12 device and a direct command queue on the chosen adapter.
3. Call that module's `DMLCreateDevice` to get an `IDMLDevice`.
4. Pass both to `OrtDmlApi::SessionOptionsAppendExecutionProvider_DML1`.

ONNX Runtime then never resolves the name `DirectML.dll`. Proof from `bench_effect.exe` without any
host DLLs loaded: after inference, the only DirectML module in the process is `onnxfx_dml.dll`.
Inside Resolve the log shows the device coming from `onnxfx_dml.dll` (1.15.4) while Resolve's
`DirectML.dll` (1.12) stays loaded but unused, at the same speed as before.

### Fixed input shapes

The depth model has symbolic `height` and `width` inputs. Left dynamic, DirectML took about 240 ms
per 1080p frame; pinned with `AddFreeDimensionOverrideByName` to the actual input size, about 60 ms.
OnnxFX creates one session per input size and rebuilds it only when the frame size changes.

DirectML also needs `DisableMemPattern` and `ORT_SEQUENTIAL` execution.

## Natron 2.5

Tested with `NatronRenderer` and a Python script (no GUI), Windows 11, 12 December 2026.

- **Linear light.** Natron reads an sRGB file, converts it to linear, and gives effects linear
  float pixels. Fed straight to the models, that is a much darker image than they were trained on:
  the person matte lost most of the person and the inverted test image came out washed out.
  The **Input colour** control fixes this; it defaults to *Linear* when the host's name contains
  "Natron" or "Nuke". With it, Natron's matte matches the standalone result to within 0.005 on
  the 0 to 1 scale.
- **Depth maps and mattes are not converted back.** They are data, so the values Natron writes are
  the model's own; viewed through an sRGB display transform they look lifted (a grey background
  instead of black). That is expected.
- **PNG output from `WriteOIIO` was sometimes corrupt** (`IDAT: CRC error`) in our runs, unrelated
  to the effect: the same renders written as TIFF were fine. Use TIFF or EXR for tests.
- No host ONNX Runtime or DirectML is loaded in Natron, so OnnxFX's own copies are the only ones.
- **`NatronRenderer -t script.py` crashes on exit** (segmentation fault, exit code 139) after the
  script has finished and the files are written. It does the same with no OnnxFX effect rendered and
  with OnnxFX not installed, so it is Natron's. Judge a run by its output files and `CASE` lines.
- **Renders in parallel and out of order.** For a 9-frame sequence Natron ran two or three renders at
  once, in the order 3, 5, 4, 6, 7, 1, 2, 8, 9. It honours `GetFramesNeeded`, so temporal smoothing
  gets its neighbouring frames. Two threads can ask for the same neighbour at once; the cache is
  checked again under the model lock, so the model still runs once per frame.
- **The first frame written can be the project size.** Rendering a 540×960 sequence, Natron wrote the
  first frame as 1920×1080 (the project format) with the image at the bottom left, and the rest at
  540×960. The pixels inside are correct.

## Video memory

Every open DirectML session keeps its buffers: a style model at 1280×720 holds about 1.1 GB, so
the five Style looks alone fill most of an 8 GB card. In an After Effects test that rendered 17
effect and look combinations in one session, the process passed its video-memory budget and every
model slowed down several times (Sky Matte from 7 ms to 52 ms, a style from 55 ms to 530 ms) as
Windows paged to system memory. Since then, after each GPU run the engine asks DXGI for the process's
usage and budget (`QueryVideoMemoryInfo`) and, above 85 % (`ONNXFX_GPU_MEM_PCT`), closes the least
recently used other sessions. The same test then kept normal speeds; a closed session reopens in
0.2 to 0.8 s. The usage counted is the whole host process's, After Effects' own included.

## Alpha for Remove

Remove keeps the layer's opaque pixels and fills the rest, so it depends on the host saying how its
alpha is stored. After Effects gives effects straight alpha (checked: colour is still there under zero
alpha); OpenFX hosts say so per image (`kOfxImageEffectPropPreMultiplication`), and the log line names
`straight-alpha` when it is. In Natron, a PNG with straight alpha read with the Read node's
**File Premult** left at *premult* comes in unpremultiplied but labelled premultiplied, and the fill
gets a bright edge; set File Premult to *unpremult* for such files.
