# Performance and temporal smoothing

Measured on 12–13 December 2026 with an RTX 3060 Ti and an i9-14900K, on 1920×1080 frames unless
stated otherwise.

## Time per frame

| Effect and path | Model input | Model time per frame | Where measured |
|---|---|---|---|
| Depth, GPU fp16 | 924×518 | ~51 ms (+ ~7 ms resize, normalise and write) | bench tool |
| Depth, GPU fp32 | 924×518 | ~78 ms | bench tool |
| Depth, GPU fp16, short side 364 | 644×364 | ~17 ms | bench tool |
| Depth, CPU fp32 | 924×518 | ~1,800 ms | bench tool |
| Person Matte, GPU fp16 | 896×512 | ~13 ms (+ ~4 ms resize, normalise and write) | bench tool |
| Selfie Parts, GPU | 256×256 | ~4 ms (+ ~6 ms resize, class and write) | bench tool |
| Person Matte, CPU fp32 | 768×512 | ~300 ms | bench tool, 1920×1280 photo |
| Line Art, GPU | short side 512 | ~45 ms | bench tool |
| Object Matte, GPU fp16 | 320×320 | ~11 ms | bench tool |
| Sky Matte, GPU fp16 | 320×320 | ~12 ms | bench tool |
| Style, GPU | 1280×720 | ~69 ms | bench tool |
| Edges, GPU | short side 512 | ~30 ms | bench tool |
| Upscale 4x, GPU fp16 | 480×270 → 1920×1080 | ~21 ms (+ ~33 ms resize and write); CPU fp32: ~1.5 s | bench tool |
| Upscale 2x, GPU fp16 | 960×540 → 3840×2160 | ~87 ms (+ ~48 ms); CPU fp32: ~6 s | bench tool |
| Track Matte, GPU fp32 | 1024×1024 | ~280 ms per tracked frame: image encoder ~95, memory attention ~130, decoder and memory ~25, rest copying (fp16 copies of these graphs do not load yet). Measured in Natron 2.5 and After Effects 2027 (151 frames in 42 s) | plug-in log |
| Remove, GPU | 512×512 | ~250 ms (CPU: ~1.3 s) | bench tool |
| Object Matte HQ, GPU fp16 | 1024×1024 | ~2 s | bench tool |

GPU and CPU results agree to within 0.001 mean absolute difference on the 0 to 1 scale for the
mattes and depth. The resize, normalise and write steps run on all CPU cores.

Playback in Resolve 20.1, measured with `ONNXFX_TRACE=1`: Person Matte alone plays at 25 fps; Depth
alone renders 12.7 frames per second, and Resolve keeps real time by skipping frames. Resolve renders
one frame at a time, on one thread, with about 9 ms between frames.

## Temporal smoothing

*Off*, *Light* or *Strong*. Each frame's result is averaged with the results of 1 (*Light*) or 2
(*Strong*) frames on each side, weighted down wherever the picture itself changed, so moving edges
are kept. The result for a frame depends only on the source frames around it, never on render order,
so playback, scrubbing and export give the same picture. Every frame's model result is cached
(512 MB by default), so in-order rendering, such as an export, runs the model once per frame;
playback that skips frames, and scrubbing, run it for the neighbours too.

Measured on 48 frames of real footage (a presenter, 540×960):

| | Flicker where the picture is still | Change at moving edges |
|---|---|---|
| Person Matte edges, Light / Strong | −32% / −43% | −4% / −7% |
| Depth, Light / Strong | −51% / −63% | small |

Extra time per frame for the matte at that size: about +4 ms (Strong) when the neighbours are
cached. Tested standalone, including shuffled render order (identical output), and in Natron, where
frames are rendered in parallel and out of order (within 0.001 of the standalone result).

In DaVinci Resolve 20.1 (Person Matte, Strong, 1080p timeline at 25 fps):

| | Speed | Model runs per frame |
|---|---|---|
| Export, 25 fps clip | 10.7 frames/s | 0.99 |
| Export, 59.94 fps clip | 7.6 frames/s | 3.3 |
| Playback, 59.94 fps clip | 5.9 frames/s (Resolve skips frames) | 2.6 |
| Playback, smoothing Off | 22.4 frames/s | 1 |

In After Effects 2027, 1080p preview with Person Matte and Strong smoothing: 16.7 frames/s. In Premiere
Pro 2027 playback: about 33 frames/s.

Use smoothing for the final render; turn it off while editing if playback matters. On a clip whose
frame rate differs from the timeline's, Resolve hands over neighbours one *source* frame apart, so
smoothing reaches less far in time and cached results cannot be reused (see
[host notes](host-notes.md)).
