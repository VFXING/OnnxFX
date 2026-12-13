// Host-independent part of OnnxFX (see engine.h). Moved out of the OpenFX plug-in unchanged.
#include "engine.h"

#include <windows.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <atomic>
#include <mutex>

#include "log.h"
#include "ort_loader.h"
#include "processing.h"

namespace onnxfx::engine {

std::wstring pluginDir() {
    HMODULE self = nullptr;
    GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                       reinterpret_cast<LPCWSTR>(&pluginDir), &self);
    wchar_t p[MAX_PATH * 2] = {};
    GetModuleFileNameW(self, p, (DWORD)std::size(p));
    std::wstring s = p;
    return s.substr(0, s.find_last_of(L"\\/"));
}

std::string env(const char* name, const char* def) {
    char buf[256];
    DWORD n = GetEnvironmentVariableA(name, buf, sizeof(buf));
    return (n > 0 && n < sizeof(buf)) ? std::string(buf, n) : std::string(def);
}

bool traceOn() {
    static const bool on = env("ONNXFX_TRACE", "0") == "1";
    return on;
}

namespace {

std::vector<EffectManifest> gEffects;
std::wstring gOrtFile = L"onnxfx_ort.dll", gDmlFile = L"onnxfx_dml.dll";

std::mutex gOrtMutex;  // guards everything in this section
bool gRuntimeTried = false, gRuntimeReady = false;
OrtRuntime gOrt;
DmlDevice gDml;
bool gDmlTried = false;

// One model session (an effect has one, or one per variant).
struct ModelSlot {
    OnnxModel* model = nullptr;  // intentionally never deleted at process exit
    int mw = 0, mh = 0;
    bool gpuFailed = false, failed = false;
    bool onGpu = false;     // the open session is DirectML's
    uint64_t lastUse = 0;   // gUseTick at the last run, for closing the least recently used session
    // The model's own input size when it declares a fixed one (0 until known). Read without the
    // lock before a frame is prepared; a stale 0 only costs one re-preparation under the lock.
    std::atomic<int> fixedW{0}, fixedH{0};
    ModelSlot() = default;
    ModelSlot(ModelSlot&& o) noexcept : model(o.model), mw(o.mw), mh(o.mh), gpuFailed(o.gpuFailed), failed(o.failed), onGpu(o.onGpu),
        lastUse(o.lastUse), fixedW(o.fixedW.load()), fixedH(o.fixedH.load()) {}
};
struct EffectState {
    std::vector<ModelSlot> slots;  // one per variant (one without variants); sized by setEffects
    int frames = 0;
};
std::vector<EffectState> gStates;
uint64_t gUseTick = 0;  // under gOrtMutex

// Model results, shared by all effects (own lock). ONNXFX_CACHE_MB, default 512.
temporal::ResultCache gCache((size_t)std::clamp(std::stoll(env("ONNXFX_CACHE_MB", "512")), 0LL, 65536LL) << 20);


bool ensureRuntime() {
    if (gRuntimeTried) return gRuntimeReady;
    gRuntimeTried = true;
    log("first render: loading private ONNX Runtime");
    log("before load, host copy -> " + describeHostOrt());
    log("before load, C++ runtime -> " + describeModule(L"msvcp140.dll"));
    std::string err;
    if (!loadOrt(pluginDir() + L"\\" + gOrtFile, gOrt, err)) {
        log("ORT LOAD FAILED: " + err);
        return false;
    }
    log("private ORT loaded: version " + gOrt.version + " from " + narrow(gOrt.loadedPath));
    gRuntimeReady = true;
    return true;
}

// One DirectML device per process, created from our renamed copy (see createDmlDevice).
bool ensureDml() {
    if (gDmlTried) return gDml.dmlDevice != nullptr;
    gDmlTried = true;
    log("adapters: " + describeAdapters());
    log("before device, " + describeModule(L"DirectML.dll"));
    std::string err;
    const int adapter = std::stoi(env("ONNXFX_DEVICE", std::to_string(bestAdapterIndex()).c_str()));
    if (adapter < 0) {
        log("no hardware GPU found: using the CPU");
        return false;
    }
    if (createDmlDevice(pluginDir() + L"\\" + gDmlFile, adapter, gDml, err)) log(gDml.description);
    else log("OWN DIRECTML DEVICE FAILED: " + err);
    return gDml.dmlDevice != nullptr;
}

// A session per effect, built for the exact input size: fixed shapes make DirectML several times
// faster (depth model: ~240 -> ~60 ms per 1080p frame). Rebuilt only when the size changes.
OnnxModel* ensureModel(size_t index, int variant, int mw, int mh) {
    const EffectManifest& fx = gEffects[index];
    ModelSlot& st = gStates[index].slots[variant];
    const std::wstring &gpuFile = fx.modelPath(true, variant), &cpuFile = fx.modelPath(false, variant);
    if (st.model && st.mw == mw && st.mh == mh) return st.model;
    if (st.failed || !ensureRuntime()) return nullptr;
    delete st.model;
    st.model = nullptr;

    OpenOptions opt;
    if (fx.pinDims) opt.fixedDims = {{fx.dimBatch, 1}, {fx.dimHeight, mh}, {fx.dimWidth, mw}};
    opt.outputName = fx.outputName, opt.outputIndex = fx.outputIndex, opt.maskInput = fx.maskInput;
    const std::string size = std::to_string(mw) + "x" + std::to_string(mh);
    std::string err;
    if (env("ONNXFX_EP", "dml") == "dml" && !st.gpuFailed && ensureDml()) {
        opt.directML = true;
        opt.dmlDevice = gDml.dmlDevice;
        opt.dmlQueue = gDml.queue;
        auto* m = new OnnxModel();
        const auto t0 = std::chrono::steady_clock::now();
        if (m->open(gOrt, gpuFile, opt, err)) {
            if (traceOn()) log(fx.id + ": " + m->describe());
            log(fx.id + ": " + narrow(gpuFile.substr(gpuFile.find_last_of(L"\\") + 1)) + " " + size + " opened on " +
                m->provider() + " in " +
                std::to_string(std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count()) + " ms");
            st.model = m, st.mw = mw, st.mh = mh, st.onGpu = true;
            return m;
        }
        log(fx.id + ": GPU OPEN FAILED (falling back to CPU): " + err);
        st.gpuFailed = true;
        delete m;
    }
    opt.directML = false;
    opt.dmlDevice = opt.dmlQueue = nullptr;
    auto* m = new OnnxModel();
    if (!m->open(gOrt, cpuFile, opt, err)) {
        log(fx.id + ": MODEL OPEN FAILED, passing frames through: " + err);
        st.failed = true;
        delete m;
        return nullptr;
    }
    log(fx.id + ": " + narrow(cpuFile.substr(cpuFile.find_last_of(L"\\") + 1)) + " " + size + " opened on CPU");
    st.model = m, st.mw = mw, st.mh = mh, st.onGpu = false;
    return m;
}

// Every open DirectML session keeps its buffers (a 720p style model: ~1.1 GB). When this process
// uses more than ONNXFX_GPU_MEM_PCT (default 85) percent of the video memory Windows budgets for
// it, close the least recently used sessions other than `keep`; they reopen when next needed.
// Past the budget Windows pages to system memory and every model slows down several times.
void trimGpuSessions(const ModelSlot* keep) {
    static const double frac = std::clamp(std::stod(env("ONNXFX_GPU_MEM_PCT", "85")), 10.0, 100.0) / 100.0;
    uint64_t usage = 0, budget = 0;
    while (gpuMemoryInfo(gDml, usage, budget) && (double)usage > frac * (double)budget) {
        ModelSlot* oldest = nullptr;
        size_t oldestFx = 0;
        for (size_t i = 0; i < gStates.size(); ++i)
            for (ModelSlot& s : gStates[i].slots)
                if (s.model && s.onGpu && &s != keep && (!oldest || s.lastUse < oldest->lastUse)) oldest = &s, oldestFx = i;
        if (!oldest) return;
        char buf[200];
        snprintf(buf, sizeof(buf), "%s: closing its GPU session to free video memory (this process uses %.0f of %.0f MB budgeted)",
                 gEffects[oldestFx].id.c_str(), usage / 1048576.0, budget / 1048576.0);
        log(buf);
        delete oldest->model;
        oldest->model = nullptr, oldest->mw = oldest->mh = 0, oldest->onGpu = false;
    }
}

}  // namespace

void setRuntimeFiles(const std::wstring& ort, const std::wstring& dml) {
    std::lock_guard<std::mutex> lock(gOrtMutex);
    gOrtFile = ort, gDmlFile = dml;
}

void setEffects(std::vector<EffectManifest> effects) {
    std::lock_guard<std::mutex> lock(gOrtMutex);
    gEffects = std::move(effects);
    gStates.resize(gEffects.size());
    for (size_t i = 0; i < gEffects.size(); ++i) gStates[i].slots.resize(std::max<size_t>(1, gEffects[i].variants.size()));
}

const std::vector<EffectManifest>& effects() { return gEffects; }

bool computeFrame(size_t index, uint64_t instance, double time, const RowFn& rowTop, int w, int h, bool linear, int cls,
                  FrameInfo& fi) {
    using Clock = std::chrono::steady_clock;
    auto msSince = [](Clock::time_point a) { return std::chrono::duration<double, std::milli>(Clock::now() - a).count(); };
    const EffectManifest& fx = gEffects[index];
    EffectManifest sized = fx;
    if (fx.resize == EffectManifest::Resize::ShortSide && !env("ONNXFX_SHORT", "").empty())
        sized.shortSide = std::clamp(std::stoi(env("ONNXFX_SHORT", "518")), 32, 4096);
    const int variant = fx.variantOf(cls);
    modelInputSize(sized, w, h, fi.mw, fi.mh, variant);
    ModelSlot& slot = gStates[index].slots[variant];
    if (const int fw = slot.fixedW.load(); fw > 0) fi.mw = fw, fi.mh = slot.fixedH.load();

    auto t0 = Clock::now();
    uint64_t key = temporal::mixKey(index, instance);
    for (uint64_t v : {(uint64_t)std::llround(time * 1000), (uint64_t)cls, (uint64_t)fi.mw, (uint64_t)fi.mh, (uint64_t)w, (uint64_t)h,
                       (uint64_t)linear})
        key = temporal::mixKey(key, v);
    if (!fx.maskInput.empty()) {  // the mask comes from the alpha: a changed mask makes a different result
        uint64_t a = 0;
        for (int y = 0; y < h; y += 2) {
            const float* r = rowTop(y);
            for (int x = 0; x < w; x += 2)
                if (r[(size_t)x * 4 + 3] < 0.999f) a = temporal::mixKey(a, ((uint64_t)y << 32) | (uint32_t)x);
        }
        key = temporal::mixKey(key, a);
    }
    std::vector<float> thumb;
    temporal::thumbnail(rowTop, w, h, thumb);
    float meanDiff = 0, maxDiff = 0;
    auto lookup = [&](std::shared_ptr<const temporal::FrameResult> r) {
        if (!r) return false;
        if (temporal::sameFrame(r->thumb, thumb, meanDiff, maxDiff)) {
            fi.result = std::move(r);
            fi.cached = true;
            return true;
        }
        if (traceOn()) {
            char buf[200];
            snprintf(buf, sizeof(buf), "%s t=%.0f: cached result rejected, source changed (thumbnail mean diff %.4f, max %.4f)",
                     fx.id.c_str(), time, meanDiff, maxDiff);
            log(buf);
        }
        return false;
    };
    const bool hit = lookup(gCache.get(key));
    fi.tPre = msSince(t0);
    if (hit) return true;

    std::vector<float> tensor, raw, mask;
    std::vector<float>* maskOut = fx.maskInput.empty() ? nullptr : &mask;
    processing::toTensor(rowTop, w, h, fi.mw, fi.mh, fx, tensor, linear, maskOut);
    std::vector<int64_t> shape;
    std::string err;
    {
        const auto tw = Clock::now();
        std::lock_guard<std::mutex> lock(gOrtMutex);
        fi.tWait = msSince(tw);
        if (lookup(gCache.peek(key))) return true;  // another render thread computed it while we waited
        OnnxModel* m = ensureModel(index, variant, fi.mw, fi.mh);
        if (!m) return false;
        // A model with a fixed input size gets that size, whatever the manifest's resize says.
        if (int fw, fh; m->fixedInputSize(fx.inputNHWC, fw, fh) && (fw != fi.mw || fh != fi.mh)) {
            ModelSlot& st = slot;
            if (!st.fixedW.load())
                log(fx.id + ": the model's input is fixed at " + std::to_string(fw) + "x" + std::to_string(fh) + ", using that instead of " +
                    std::to_string(fi.mw) + "x" + std::to_string(fi.mh));
            st.fixedW = fw, st.fixedH = fh, st.mw = fw, st.mh = fh;  // st.mw/mh: the open session fits this size
            fi.mw = fw, fi.mh = fh;
            processing::toTensor(rowTop, w, h, fi.mw, fi.mh, fx, tensor, linear, maskOut);
        }
        fi.provider = m->provider();
        auto t1 = Clock::now();
        if (!m->runRaw(tensor.data(), fx.inputShape(fi.mw, fi.mh), raw, shape, err, maskOut ? mask.data() : nullptr)) {
            log(fx.id + ": RUN FAILED: " + err);
            return false;
        }
        fi.tInf = msSince(t1);
        slot.lastUse = ++gUseTick;
        if (slot.onGpu) trimGpuSessions(&slot);
        fi.frame = ++gStates[index].frames;
        // Stored before the lock is released, so a thread waiting for the same frame finds it.
        auto t2 = Clock::now();
        auto r = std::make_shared<temporal::FrameResult>();
        if (!processing::modelResult(raw, shape, fx, cls, r->ow, r->oh, r->chans, err)) {
            log(fx.id + ": OUTPUT MISMATCH: " + err);
            return false;
        }
        r->planes = std::move(raw);
        temporal::lumaGuide(rowTop, w, h, r->ow, r->oh, r->guide);
        r->thumb = std::move(thumb);
        fi.tPost = msSince(t2);
        gCache.put(key, r);
        fi.result = std::move(r);
    }
    return true;
}


void finish(const FrameInfo& center, const std::vector<std::pair<const FrameInfo*, int>>& neighbours, int radius, int w, int h,
            std::vector<float>& out) {
    const temporal::FrameResult& c = *center.result;
    if (neighbours.empty() || radius <= 0) {
        processing::resizeResult(c.planes, c.ow, c.oh, c.chans, w, h, out);
        return;
    }
    std::vector<temporal::Sample> samples{{center.result.get(), 0}};
    for (const auto& [fi, k] : neighbours) samples.push_back({fi->result.get(), k});
    std::vector<float> blended;
    temporal::blend(samples, radius, kSmoothSigma, blended);
    processing::resizeResult(blended, c.ow, c.oh, c.chans, w, h, out);
}

void cacheStats(size_t& hits, size_t& misses, size_t& bytes) { gCache.stats(hits, misses, bytes); }

std::mutex& runtimeMutex() { return gOrtMutex; }

OnnxModel* openPipelineModel(const std::string& label, const std::wstring& path,
                             const std::vector<std::pair<std::string, int64_t>>& fixedDims) {
    if (!ensureRuntime()) return nullptr;
    OpenOptions opt;
    opt.multiIO = true;
    opt.fixedDims = fixedDims;
    const std::string file = narrow(path.substr(path.find_last_of(L"\\") + 1));
    std::string err;
    if (env("ONNXFX_EP", "dml") == "dml" && ensureDml()) {
        opt.directML = true, opt.dmlDevice = gDml.dmlDevice, opt.dmlQueue = gDml.queue;
        auto* m = new OnnxModel();
        const auto t0 = std::chrono::steady_clock::now();
        if (m->open(gOrt, path, opt, err)) {
            if (traceOn()) log(label + ": " + m->describe());
            log(label + ": " + file + " opened on " + m->provider() + " in " +
                std::to_string(std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count()) + " ms");
            return m;
        }
        log(label + ": " + file + " GPU OPEN FAILED (trying the CPU): " + err);
        delete m;
    }
    opt.directML = false, opt.dmlDevice = opt.dmlQueue = nullptr;
    auto* m = new OnnxModel();
    if (!m->open(gOrt, path, opt, err)) {
        log(label + ": " + file + " OPEN FAILED: " + err);
        delete m;
        return nullptr;
    }
    log(label + ": " + file + " opened on CPU");
    return m;
}

}  // namespace onnxfx::engine
