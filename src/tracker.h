// Object tracking with SAM 2.1 (Hiera-Tiny) and its video memory: the user draws a box (or clicks
// a point) on one frame, the key frame, and the object's matte follows it through the clip.
//
// SAM 2 tracks frame by frame: frame t's matte depends on the memory of the frames between the key
// frame and t. Hosts render out of order (scrubbing, Resolve's playback), so the tracker keeps, per
// track, every frame's matte and the memory at its frontier (the last frame tracked in each
// direction). A frame inside the tracked range is a lookup; a frame past the frontier first tracks
// the frames in between, fetched from the host. The result for a frame therefore never depends on
// the order of renders, only on the key frame, the prompt and the source frames.
//
// A track is identified by (effect, instance, key frame, prompt, input colour). A change of the
// source (a different clip, a grade upstream) is noticed by the thumbnail check on the frame being
// rendered (see temporal.h) and starts the track again from the key frame.
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "engine.h"

namespace onnxfx::tracker {

constexpr int kMaskRes = 256;  // the stored matte per frame, stretched over the frame

// Box corners in 0..1 of the frame, top-down. A box smaller than half a percent is a click at its centre.
struct Prompt {
    float x0 = 0.4f, y0 = 0.4f, x1 = 0.6f, y1 = 0.6f;
};

// Hands the source frame `frame` to use(rows, w, h) as top-down float RGBA rows. Returns false when
// the host cannot give that frame (outside the clip).
using UseFn = std::function<void(const engine::RowFn&, int, int)>;
using FetchFn = std::function<bool(int frame, const UseFn& use)>;

struct Info {
    int tracked = 0;      // frames tracked by this call
    bool cached = false;  // the matte was already there
    double ms = 0;        // time spent tracking
    std::string provider;
};

// The object's matte at `frame` (kMaskRes x kMaskRes, 0..1, top-down). rows/w/h: that frame's
// source. aborted(): checked between frames, so a long track can be cancelled; the frames tracked
// so far are kept. Returns false (and logs why) when the matte cannot be made.
bool matte(size_t index, uint64_t instance, int keyFrame, const Prompt& prompt, bool linear, int frame, const engine::RowFn& rows, int w,
           int h, const FetchFn& fetch, const std::function<bool()>& aborted, std::vector<float>& out, Info& info);

// The frames that rendering `frame` would read to track first (from..to, inclusive, the key frame
// included when the track has not started). False when there are none: the matte is there.
bool pending(size_t index, uint64_t instance, int keyFrame, const Prompt& prompt, bool linear, int frame, int& from, int& to);

}  // namespace onnxfx::tracker
