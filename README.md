# OnnxFX

**Turn an ONNX image model into a GPU effect for After Effects, Premiere Pro, DaVinci Resolve and
other OpenFX hosts, with a JSON file instead of a plug-in.**

Free and open source (Apache-2.0). Everything runs on your own machine; nothing is uploaded.

[![Latest release](https://img.shields.io/github/v/release/VFXING/OnnxFX?include_prereleases&label=download)](https://github.com/VFXING/OnnxFX/releases/latest)
[![License](https://img.shields.io/github/license/VFXING/OnnxFX)](LICENSE)
![Windows](https://img.shields.io/badge/platform-Windows%2010%20%7C%2011-blue)

![An effect folder (an ONNX model and its manifest) goes through one engine, the same for every host, and appears as an effect in Resolve, Natron, After Effects and Premiere Pro](docs/images/model-to-effect.svg)

OnnxFX comes with ready effects: mattes, depth, line art, painting styles, edges, upscaling, object
tracking and object removal. They are what most people install it for, and they are also the proof of
the idea: each one is a folder in [`effects/`](effects) with its model files and a manifest, run by the
same engine that runs yours.

**[Install the effects](#download-and-install)** · **[Add your own model](#add-your-own-model)** ·
**[How it works](#how-it-works)**

> **Status: 0.2.0, Windows only.** Tested on Windows 11 with an NVIDIA GPU in After Effects 2027,
> Premiere Pro 2027, DaVinci Resolve 20.1 (free) and Natron 2.5. Expect rough edges;
> [reports](https://github.com/VFXING/OnnxFX/issues/new/choose) of what works or fails on your setup
> help most.

## The problem

New vision models are published as ONNX files all the time: mattes, depth, segmentation,
restoration. Using one in an editor means writing a native plug-in for each host API (OpenFX, the After
Effects SDK) and then solving the same problems every time:

- **The host's own AI libraries.** DaVinci Resolve 20.1 loads its own ONNX Runtime (1.13) and
  DirectML (1.12) into its process before any plug-in. A plug-in linked the usual way silently binds to
  those copies, and GPU sessions fail ([details](docs/host-notes.md#onnx-runtime-isolation)).
- **Frames differ per host.** Resolve hands over display-encoded pixels, Natron linear light; image
  rows run bottom-up; sizes change with proxies and render scale.
- **Models differ per model.** Fixed or free input sizes, channels first or last, mean and std,
  float16, class scores, outputs smaller than the input.
- **The GPU path is fragile.** DirectML refuses some operations and quantized files; sessions are much
  faster with fixed shapes; video memory is shared with the host.
- **Video is not a stack of photos.** Per-frame results flicker, and the host asks for the same frame
  again and again while you scrub.

OnnxFX solves these once, in one engine, and leaves the part that changes per model to a manifest.

## What is in the box

| Part | What it does | Where |
|---|---|---|
| Engine | Runs a model on a frame: resize and normalise, its own ONNX Runtime 1.24 with its own DirectML device (CPU fallback), output mapping, temporal smoothing, result cache, video-memory budget | `src/engine.*`, `src/ort_loader.*`, `src/processing.h` |
| Host layers | An OpenFX plug-in and an After Effects / Premiere Pro plug-in, each a thin layer over the engine | `src/plugin.cpp`, `src/ae/` |
| Manifest format | Says how to feed a model and read its output, in a short JSON file | [docs/manifest.md](docs/manifest.md) |
| Model tools | Draft a manifest from any ONNX file; repair models that fail on the GPU | `tools/inspect_model.py`, `tools/prepare_model.py` |
| Effects | Twelve ready effects, each a folder with a manifest | [`effects/`](effects) |

## Effects

![One street photo and what eight OnnxFX effects make of it: depth, line art, painting styles, edges and a sky matte](docs/images/gallery.jpg)

<sub>Every tile rendered by the plug-in's own code on the GPU (`tools/make_gallery.py`). Photo:
Herzog-Friedrich-Straße, Innsbruck, by [Wilfredo Rodríguez](https://commons.wikimedia.org/wiki/File:Herzog-Friedrich-Stra%C3%9Fe_in_Innsbruck%27s_Historic_Old_Town,_Austria.jpg), CC0.</sub>

![Track Matte: a box drawn on frame 0 around a runner, and the runner cut out on frames 50, 100 and 149](docs/images/track_matte.jpg)

<sub>Track Matte: one box on frame 0; the matte follows the runner for 150 frames. Rendered through the
plug-in's engine (`tests/track_test.cpp`) and shown as its alpha cut-out on a dark background. Video:
Pexels, clip 4065468 ([Pexels licence](https://www.pexels.com/license/)).</sub>

| Effect | What it does | Model (licence) | GPU time, 1080p |
|---|---|---|---|
| **Person Matte** | Separates people from the background. Output as a grey matte or a cut-out with alpha | [MODNet](https://github.com/ZHKKKe/MODNet) (Apache-2.0) | ~17 ms |
| **Selfie Parts** | Hair, face skin, body skin, clothes or accessories as a matte. Made for people close to the camera | Google [MediaPipe selfie multiclass](https://huggingface.co/senty-au/selfie_multiclass_256x256-ONNX) (Apache-2.0) | ~9 ms |
| **Object Matte** | Separates the main subject, whatever it is: a person, a car, a product. Soft edges | [U²-Net](https://github.com/xuebinqin/U-2-Net) (Apache-2.0) | ~11 ms |
| **Sky Matte** | A matte of the sky, for sky replacement. Water that mirrors the sky can count as sky | [Sky segmentation U²-Net](https://github.com/xiongzhu666/Sky-Segmentation-and-Post-processing) (MIT) | ~12 ms |
| **Depth** | Relative depth, near is white | [Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf) (Apache-2.0) | ~58 ms |
| **Line Art** | The frame as a drawing, dark lines on white. Fine or Bold | [Informative Drawings](https://github.com/carolineec/informative-drawings) (MIT) | ~45 ms |
| **Style** | Repaints the frame: Mosaic, Candy, Rain Princess, Udnie or Pointillism | [Fast neural style](https://github.com/onnx/models/tree/main/validated/vision/style_transfer/fast_neural_style) (BSD-3-Clause) | ~69 ms |
| **Edges** | White edges on black, cleaner than a Find Edges filter | [DexiNed](https://github.com/xavysp/DexiNed) (MIT) | ~30 ms |
| **Upscale** | Brings back sharp edges in footage that was enlarged (a small clip on a bigger timeline, a zoom). Pick 2x or 4x, how much it was enlarged. Edges come back clean; fine texture turns smoother | [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) general x4v3 (BSD-3-Clause) | ~54 ms (4x), ~135 ms (2x) |
| **Track Matte** | Draw a box around any object on one frame (the key frame); its matte follows the object through the shot, forwards and backwards, and things passing in front are left out | [SAM 2.1](https://github.com/facebookresearch/sam2) Hiera-Tiny with video memory (Apache-2.0) | ~280 ms per tracked frame |
| **Remove** (add-on) | Removes objects: mask one out (a Subtract mask in After Effects) and the hole is filled from its surroundings. Works at 512×512, so large fills are soft | [LaMa](https://github.com/advimman/lama) (Apache-2.0) | ~250 ms |
| **Object Matte HQ** (build from source) | Finer subject mattes, for final renders | [BiRefNet lite](https://github.com/ZhengPeng7/BiRefNet) (MIT) | ~2 s |

Times are for an RTX 3060 Ti; more measurements are in [docs/performance.md](docs/performance.md).
Every effect except Track Matte takes the plain path in the diagram above: a manifest and its model
files. SAM 2.1 needs five graphs and a memory of earlier frames, so the Track Matte manifest selects a
video pipeline built into the engine (`"pipeline": {"kind": "sam2_video"}`, see `src/tracker.cpp`).

**Upscale works on the enlarged picture.** An effect sees a layer's own pixels, before the host scales
it, so apply Upscale where the footage is already at the bigger size: in After Effects, on a precomp
that contains the scaled layer (or on an adjustment layer above it).

**Track Matte tracks frame by frame.** Put the box corners around the object (or both corners on one
spot to pick what is under it) and click *Use current frame as key frame*. The first render of a frame
tracks every frame between it and the key frame, about 3.5 frames a second on an RTX 3060 Ti in After
Effects, Premiere Pro and Natron (Resolve is slower, about 1.5 s a frame), so a frame 10 seconds away
takes 1.5 to 7 minutes once; after that each frame is ready instantly, in any order. Moving the box or
the key frame starts again. The matte is 256×256 stretched over the frame, so its edges are soft.

Controls:

- **Output** (mattes and depth): *Grey* shows the result; *Cut-out (alpha)* keeps the picture and uses
  the result as its alpha.
- **Temporal smoothing** (*Off*, *Light*, *Strong*; every effect except Track Matte, which has its own
  memory): reduces flicker by blending each result with its neighbouring frames, less where the
  picture moves. Turn it on for the final render; it costs playback speed.
- **Input colour**: Resolve passes display-encoded pixels, Natron and Nuke pass linear light. With
  *Linear*, the frame is encoded to sRGB for the model and RGB results are decoded back. The default
  follows the host.

## Download and install

Get the latest version from [Releases](https://github.com/VFXING/OnnxFX/releases/latest).

1. Close your video editors.
2. Run `OnnxFX-<version>-win64-setup.exe` and choose the hosts: OpenFX (Resolve, Fusion, Natron),
   After Effects and Premiere Pro, or both. It needs administrator rights.
3. The installer is not code-signed yet, so Windows SmartScreen warns: **More info → Run anyway**.
4. Find the effects:
   - After Effects: **Effect → OnnxFX**
   - Premiere Pro: **Video Effects → Plugins → OnnxFX**
   - Resolve: Effects library, **OpenFX → Filters → OnnxFX**

| Part | Installed to |
|---|---|
| OpenFX | `OnnxFX.ofx.bundle` in `C:\Program Files\Common Files\OFX\Plugins` |
| After Effects and Premiere Pro | an `OnnxFX` folder in `C:\Program Files\Adobe\Common\Plug-ins\7.0\MediaCore` (both apps read it) |

The two zips on the release page hold the same files for a manual install. Uninstalling removes both
parts and leaves your own effects in `%APPDATA%\OnnxFX\effects`.

**Remove** is a separate download (`OnnxFX-<version>-remove-addon.zip`, its model is 208 MB): unzip
it so that the folder becomes `%APPDATA%\OnnxFX\effects\remove`, then restart the editor.

Requirements: Windows 10 or 11, 64-bit. A DirectX 12 GPU for GPU speed; without one, OnnxFX runs on
the CPU.

## Add your own model

An ONNX vision model that takes one image and returns an image, a matte, a depth map or class scores
can become an effect without writing code:

```powershell
pip install onnx onnxruntime
python tools\inspect_model.py C:\models\my_model.onnx --write "$env:APPDATA\OnnxFX\effects\my_effect"
```

1. **Draft.** The inspector reads the model, runs it once on the CPU, and writes a `manifest.json`
   next to a copy of the model. It marks what it had to guess.
2. **Check.** Compare the guesses (mean and std, class names, output range) with the model's
   documentation; the format is in [docs/manifest.md](docs/manifest.md). `manifest_test.exe` and
   `bench_effect.exe` run the effect outside a host.
3. **Restart the editor.** OpenFX hosts list every folder in `%APPDATA%\OnnxFX\effects` under its own
   name. After Effects and Premiere Pro only offer effects declared when the plug-in was built, so they
   have four slots, **OnnxFX Custom 1** to **4**: add `"adobe_slot": 1` (to 4) to the manifest.

In the [compatibility sweep](docs/compatibility.md), public mattes, depth, segmentation and face-parsing
models were drafted this way without hand edits: 23 of 26 CPU and GPU runs worked as drafted, and the
three failed runs, on two quantized files, worked after one repair step. Models that fail on the
GPU can often be repaired: `tools\prepare_model.py` turns quantized (QDQ) models back into float,
converts to float16, makes input sizes dynamic, and rewrites operations DirectML refuses.

| Fits | Does not fit (yet) |
|---|---|
| One image input, channels first or last, any float or 8-bit type | Several inputs: text prompts, point prompts, several frames (refused with a message that lists them) |
| A one-channel map out: matte, depth, edges | Outputs that are not images: boxes, keypoints, captions |
| An RGB image out: style transfer, restoration, upscaling (`"divide"`) | Models that need state across frames; Track Matte shows what that takes: a pipeline in C++ |
| Class scores out: segmentation, with a **Class** popup | Video models that read a window of frames at once |
| Image plus mask in, for inpainting (`"input": {"mask": ...}`) | |

Use only models whose licence allows your use, and put it in the manifest: many popular vision models
are non-commercial.

## Hosts

| Host | State |
|---|---|
| After Effects 2027, Windows | Tested: every effect and every Style, Line Art and class choice through the render queue, 8-, 16- and 32-bit projects, Remove with a Subtract mask, the Custom slots, Upscale, Track Matte |
| Premiere Pro 2027, Windows | Tested: Depth, Person Matte and Selfie Parts in playback and an H.264 export; Track Matte. The other effects are not tested in Premiere Pro yet |
| DaVinci Resolve 20.1 free, Windows | Tested: Depth and Person Matte, playback and export, temporal smoothing; Track Matte (about 5× slower than in the other hosts) |
| Natron 2.5, Windows | Tested with the command-line renderer: every effect, including Remove, Upscale and Track Matte |
| Resolve Studio, Fusion, Nuke, Vegas | Not tested yet |
| Older After Effects and Premiere Pro versions | Not tested yet |
| AMD and Intel GPUs | Not tested yet (DirectML on Windows' software GPU gives the same results as on NVIDIA) |
| macOS | Not available (needs a Core ML path) |

## How it works

![OnnxFX inside the host process: the plug-in uses its own renamed ONNX Runtime and DirectML, never the host's](docs/images/architecture.svg)

- **Its own runtime, loaded late.** ONNX Runtime ships inside the plug-in as `onnxfx_ort.dll` and is
  loaded by full path on the first render, never while the host scans plug-ins. Nothing links against
  `onnxruntime.lib`, so the plug-in cannot bind to the host's copy (Resolve 20.1 ships 1.13).
- **Its own GPU device.** OnnxFX creates the DirectML device from its own `onnxfx_dml.dll` and hands it
  to ONNX Runtime, so the host's older `DirectML.dll` is never used.
- **Fixed input shapes.** The session is created for the exact model input size. On DirectML this took
  the depth model from ~240 ms to ~60 ms per frame.
- **Video memory budget.** When the host process nears its video-memory budget, OnnxFX closes its least
  recently used models; they reopen when needed.
- **Fails soft.** If the GPU path fails it falls back to the CPU, and if that fails the frame passes
  through unchanged. Everything is written to `%TEMP%\OnnxFX\onnxfx.log`.

The details, including the host quirks that cost the most time, are in [docs/host-notes.md](docs/host-notes.md).

## Known limitations

- Windows only.
- Image models only: one frame in, one image, matte or class map out (see [what fits](#add-your-own-model)).
- After Effects and Premiere Pro show at most four of your own models at once (the Custom slots).
- Person Matte is trained on portraits: thin objects, and objects people hold, can be partly included.
- Track Matte edges are soft (256×256 matte), it follows one object per effect, and it is about 5×
  slower in Resolve than in the other hosts.
- Smoothing on a clip whose frame rate differs from the timeline's costs 2–3× more model runs in
  Resolve, and reaches less far in time.
- Remove works frame by frame: fills can change from one frame to the next on moving shots. Draw the
  mask past the frame edge where the object touches it.
- The download is large (~670 MB), almost all of it models.

## Build from source

You need Windows 10 or 11 (x64), Visual Studio 2022 with *Desktop development with C++*, and Python 3
with `onnx`, `onnxconverter-common`, `numpy` and `pillow` (`get_models.ps1` converts some models).

```powershell
pip install onnx onnxconverter-common numpy pillow
.\scripts\setup_deps.ps1     # ONNX Runtime 1.24.4 + DirectML 1.15.4 from NuGet, hash-checked
.\scripts\get_models.ps1     # model files (~800 MB), hash-checked, some converted
.\scripts\build.ps1          # builds build\bundle\OnnxFX.ofx.bundle (and build\ae\OnnxFX, see below)
```

Try it in Resolve without installing anything (close Resolve first):

```powershell
$env:OFX_PLUGIN_PATH = "$PWD\build\bundle"; & "C:\Program Files\Blackmagic Design\DaVinci Resolve\Resolve.exe"
```

To install for every OpenFX host, run `.\scripts\install.ps1` (administrator rights; it copies only
`OnnxFX.ofx.bundle` into `C:\Program Files\Common Files\OFX\Plugins`).

### After Effects and Premiere Pro

The Adobe plug-in needs the [After Effects SDK](https://developer.adobe.com/after-effects/) (free,
with an Adobe account; it is not in this repository). Point the build at its `Examples` folder once;
the build remembers it:

```powershell
.\scripts\build.ps1 -AeSdkDir "C:\path\to\AfterEffectsSDK\Examples"   # also builds build\ae\OnnxFX
```

Without the SDK the build skips this part. To try it, make the folder
`C:\Program Files\Adobe\Common\Plug-ins\7.0\MediaCore\OnnxFX` writable once (see the top of
`scripts\deploy_adobe.ps1`), close both apps, and run `.\scripts\deploy_adobe.ps1`.

The Adobe folder ships the runtime as `onnxfx_ort.bin` and `onnxfx_dml.bin`: Premiere Pro loads every
`.dll` in its plug-in folders while it scans them, and these must load only when an effect first renders.

The release (installer, zips and the Remove add-on): `scripts\package.ps1 -Version 0.2.0` (needs
[Inno Setup 6](https://jrsoftware.org/isinfo.php)).

### Settings for testing

Read once, on the first render. Set them in the same shell before starting the host.

| Variable | Values | Default |
|---|---|---|
| `ONNXFX_EP` | `dml` (GPU) or `cpu` | `dml` |
| `ONNXFX_SHORT` | overrides `short_side` for every effect that resizes by short side | from the manifest |
| `ONNXFX_DEVICE` | DXGI adapter index | the adapter with the most video memory |
| `ONNXFX_CACHE_MB` | size of the result cache in MB (0 turns it off) | `512` |
| `ONNXFX_GPU_MEM_PCT` | when the host process uses more than this percentage of its video-memory budget, OnnxFX closes its least recently used GPU sessions (they reopen when needed) | `85` |
| `ONNXFX_TRACE` | `1` logs one line per render call with timings | off |

### Tools and tests

- `build\Release\bench_effect.exe` runs any effect folder through the same code as the plug-in and
  prints timings. `--host-ort` and `--host-dml` load a host's own DLLs first to reproduce its process;
  `--frames N --smooth R [--order shuffle]` renders a sequence with temporal smoothing.
- `build\Release\manifest_test.exe` checks that manifests load and that broken ones are rejected clearly.
- `build\Release\coexist_test.exe` checks that the private runtime loads next to another ONNX Runtime.
- `tests\compat_test.py` runs small generated models of every supported input and output layout on the CPU and the GPU.
- `tests\model_sweep.py` downloads public ONNX models, drafts their manifests and runs them ([results](docs/compatibility.md)).
- `tests\ae_render_test.jsx` and `tests\natron_render_test.py` render every effect in After Effects and Natron without the mouse.
- `tools\make_gallery.py` builds the effects gallery on this page.

## Repository layout

```
effects/        one folder per effect: manifest.json (model files are downloaded)
src/            OpenFX plug-in, shared engine, runtime loader, manifest reader (C++20)
src/ae/         After Effects / Premiere Pro plug-in and its PiPL resources
tests/          bench, manifest, compatibility and host render tests
tools/          model inspector and repair tools, test model, gallery image
scripts/        dependencies, models, build, install, package, Adobe deploy
installer/      Inno Setup script
docs/           manifest format, host notes, performance, compatibility, models tried
third_party/    OpenFX headers (BSD-3-Clause), model licences; ONNX Runtime is downloaded, not committed
```

## Next

1. Test reports from more hosts (Resolve Studio, Fusion, Nuke, Vegas) and from AMD and Intel GPUs.
2. A code-signed installer.
3. Faster Track Matte in Resolve, and finer Track Matte edges.
4. macOS, with a Core ML path.

## Help wanted: bring it to more apps

OnnxFX is tested in After Effects, Premiere Pro, Resolve and Natron because those are the apps I have.
If you use **Nuke, Fusion Studio, Vegas, Flame, Baselight, HitFilm, Blender, TouchDesigner** or any
other host, you can help, and you don't need to be a C++ developer to start:

- **Try it and report.** The OpenFX bundle may already work in your host. Open an issue with what
  happened and the log; a report that everything works is useful too.
- **Port it.** The engine (`src/engine.*`, `src/ort_loader.*`, `src/processing.h`) knows nothing about
  any host; `src/plugin.cpp` (OpenFX) and `src/ae/ae_plugin.cpp` (Adobe) are thin layers around it. A
  plug-in for another host API is one more such layer: fork the repository and go.
- **macOS.** The same design on ONNX Runtime's Core ML execution provider is the biggest
  missing piece.
- **Add effects.** Share a manifest for a model with a permissive licence (see
  [Add your own model](#add-your-own-model)).

Forks, ports and pull requests are all welcome. If you build something on it, open an issue so it can
be linked here.

## Contributing

Bug reports with the host, its version, your GPU and the log file are the most useful thing right now;
so are working manifests for models with permissive licences. See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

OnnxFX is licensed under the [Apache License 2.0](LICENSE). Third-party components and models keep
their own licences: the bundled models are Apache-2.0, MIT or BSD-3-Clause, and ONNX Runtime is MIT;
see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Only the Small Depth Anything V2 model is
Apache-2.0; the Base, Large and Giant models are CC-BY-NC-4.0 and are not used here.
