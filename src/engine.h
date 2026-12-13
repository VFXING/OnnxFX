// Host-independent part of OnnxFX: the private runtime, one model session per effect, the result
// cache and temporal smoothing. Host adapters (plugin.cpp for OpenFX, ae_plugin.cpp for After
// Effects and Premiere Pro) only convert pixels and parameters and call into this.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "manifest.h"
#include "temporal.h"

namespace onnxfx {
class OnnxModel;
}

namespace onnxfx::engine {

// Folder of the module (.ofx or .aex) this code is linked into.
std::wstring pluginDir();
std::string env(const char* name, const char* def);
// ONNXFX_TRACE=1: detailed per-render logging.
bool traceOn();

// File names of the private runtime in pluginDir(). Default onnxfx_ort.dll / onnxfx_dml.dll; the
// Adobe build uses .bin, because Premiere Pro loads every .dll in its plug-in folders while scanning.
void setRuntimeFiles(const std::wstring& ort, const std::wstring& dml);

// The effects this module offers, set once at scan time; indices are stable afterwards.
void setEffects(std::vector<EffectManifest> effects);
const std::vector<EffectManifest>& effects();

constexpr float kSmoothSigma = 0.04f;  // source luma change (0..1) at which a neighbour's weight falls to 1/e

// Top-down rows of a float RGBA image: rowTop(0) is the top row.
using RowFn = std::function<const float*(int yTop)>;

// Model result for one source frame, from the cache or by running the model.
struct FrameInfo {
    std::shared_ptr<const temporal::FrameResult> result;
    int mw = 0, mh = 0, frame = 0;
    bool cached = false;
    std::string provider;
    double tPre = 0, tInf = 0, tWait = 0, tPost = 0;
};

// instance: anything unique per effect instance (a pointer); time: in host units, compared to 1/1000.
// A cached result is used only if a thumbnail of the source still matches (see temporal.h).
bool computeFrame(size_t index, uint64_t instance, double time, const RowFn& rowTop, int w, int h, bool linear, int cls,
                  FrameInfo& fi);

// The result for a frame at w x h (planar, FrameResult::chans planes), blended with its
// neighbours' results when there are any. neighbours: (result, offset in frames).
void finish(const FrameInfo& center, const std::vector<std::pair<const FrameInfo*, int>>& neighbours, int radius, int w, int h,
            std::vector<float>& out);

void cacheStats(size_t& hits, size_t& misses, size_t& bytes);

// For multi-model pipelines (tracker.cpp). Every model run, here and there, holds runtimeMutex():
// there is one GPU queue. openPipelineModel opens path with any number of inputs and outputs, on
// the GPU when it can (else the CPU), with symbolic dimensions pinned; call it with the mutex held.
// Returns null (and logs why) on failure.
std::mutex& runtimeMutex();
OnnxModel* openPipelineModel(const std::string& label, const std::wstring& path,
                             const std::vector<std::pair<std::string, int64_t>>& fixedDims);

}  // namespace onnxfx::engine
