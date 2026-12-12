// OnnxFX OpenFX plug-in. One binary, two effects for now:
//  - OnnxFX Probe (com.onnxfx.probe): runs invert.onnx. A smoke test that the private runtime works in the host.
//  - OnnxFX Depth (com.onnxfx.depth): Depth Anything V2 Small (Apache-2.0) on the GPU through DirectML.
//
// Isolation rules (see docs/host-notes.md):
//  - ONNX Runtime is never touched during the host's plug-in scan (load/describe). It loads on first render.
//  - The runtime is a renamed private copy (onnxfx_ort.dll) loaded by full path, used through the C API only.
//  - The DirectML device is created from our own renamed DirectML (onnxfx_dml.dll), so a host's
//    DirectML.dll is never used.
//  - Every failure falls back (GPU -> CPU -> pass-through) and is logged; the host must never crash.
// Environment overrides (read on first render):
//  ONNXFX_EP=cpu|dml (default dml)   ONNXFX_MODEL=fp16|fp32 (default fp16 on GPU, fp32 on CPU)
//  ONNXFX_SHORT=<model short side, default 518>   ONNXFX_DEVICE=<DXGI adapter index, default: most VRAM>

#include <windows.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include "depth.h"
#include "log.h"
#include "ofxCore.h"
#include "ofxImageEffect.h"
#include "ofxProperty.h"
#include "ort_loader.h"

using namespace onnxfx;

namespace {

OfxHost* gHost = nullptr;
const OfxPropertySuiteV1* gProp = nullptr;
const OfxImageEffectSuiteV1* gFx = nullptr;

std::mutex gOrtMutex;  // guards everything below
bool gRuntimeTried = false, gRuntimeReady = false;
OrtRuntime gOrt;
OnnxModel* gInvert = nullptr;  // models are intentionally never deleted at process exit
OnnxModel* gDepth = nullptr;
bool gInvertTried = false;

std::wstring pluginDir() {  // ...\OnnxFX.ofx.bundle\Contents\Win64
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

std::string hostName() {
    char* name = nullptr;
    if (gHost && gProp && gProp->propGetString(gHost->host, kOfxPropName, 0, &name) == kOfxStatOK && name) return name;
    return "?";
}

// All ensure* functions are called with gOrtMutex held.
bool ensureRuntime() {
    if (gRuntimeTried) return gRuntimeReady;
    gRuntimeTried = true;
    log("first render: loading private ONNX Runtime");
    log("before load, host copy -> " + describeHostOrt());
    log("before load, C++ runtime -> " + describeModule(L"msvcp140.dll"));
    std::string err;
    if (!loadOrt(pluginDir() + L"\\onnxfx_ort.dll", gOrt, err)) {
        log("ORT LOAD FAILED: " + err);
        return false;
    }
    log("private ORT loaded: version " + gOrt.version + " from " + narrow(gOrt.loadedPath));
    gRuntimeReady = true;
    return true;
}

OnnxModel* ensureInvert() {
    if (gInvertTried) return gInvert;
    gInvertTried = true;
    if (!ensureRuntime()) return nullptr;
    auto* m = new OnnxModel();
    std::string err;
    if (!m->open(gOrt, pluginDir() + L"\\..\\Resources\\invert.onnx", err)) {
        log("INVERT MODEL OPEN FAILED: " + err);
        return nullptr;
    }
    return gInvert = m;
}

// One depth session per model input size: fixed shapes make DirectML ~4-5x faster
// (measured: 240 -> 60 ms per 1080p frame on an RTX 3060 Ti). Rebuilt only if the frame size changes.
int gDepthMW = 0, gDepthMH = 0;
bool gDmlFailed = false, gDepthFailed = false;

OnnxModel* ensureDepth(int mw, int mh) {
    if (gDepth && gDepthMW == mw && gDepthMH == mh) return gDepth;
    if (gDepthFailed || !ensureRuntime()) return nullptr;
    delete gDepth;
    gDepth = nullptr;
    const std::wstring dir = pluginDir();
    auto modelPath = [&](const std::string& prec) {
        return dir + L"\\..\\Resources\\depth_v2_small_" + std::wstring(prec.begin(), prec.end()) + L".onnx";
    };
    OpenOptions opt;
    opt.fixedDims = {{"batch_size", 1}, {"height", mh}, {"width", mw}};
    std::string err;
    if (env("ONNXFX_EP", "dml") == "dml" && !gDmlFailed) {
        // One DirectML device per process, created from our renamed copy (see createDmlDevice).
        static DmlDevice dev;
        static bool devTried = false;
        if (!devTried) {
            devTried = true;
            log("adapters: " + describeAdapters());
            log("before device, " + describeModule(L"DirectML.dll"));
            std::string devErr;
            const int adapter = std::stoi(env("ONNXFX_DEVICE", std::to_string(bestAdapterIndex()).c_str()));
            if (createDmlDevice(dir + L"\\onnxfx_dml.dll", adapter, dev, devErr)) log(dev.description);
            else log("OWN DIRECTML DEVICE FAILED: " + devErr);
        }
        opt.directML = true;
        opt.dmlDevice = dev.dmlDevice;
        opt.dmlQueue = dev.queue;
        if (!dev.dmlDevice) {  // fallback: ORT creates the device (may bind a host's DirectML.dll)
            opt.deviceId = std::stoi(env("ONNXFX_DEVICE", std::to_string(bestAdapterIndex()).c_str()));
        }
        const std::string prec = env("ONNXFX_MODEL", "fp16");
        auto* m = new OnnxModel();
        const auto t0 = std::chrono::steady_clock::now();
        if (m->open(gOrt, modelPath(prec), opt, err)) {
            log("depth model " + prec + " " + std::to_string(mw) + "x" + std::to_string(mh) + " opened on " + m->provider() +
                " in " + std::to_string(std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count()) +
                " ms; " + describeModule(L"DirectML.dll"));
            gDepthMW = mw, gDepthMH = mh;
            return gDepth = m;
        }
        log("DIRECTML OPEN FAILED (falling back to CPU): " + err);
        gDmlFailed = true;
        delete m;
    }
    opt.directML = false;
    const std::string prec = env("ONNXFX_MODEL", "fp32");
    auto* m = new OnnxModel();
    if (!m->open(gOrt, modelPath(prec), opt, err)) {
        log("DEPTH MODEL OPEN FAILED: " + err);
        gDepthFailed = true;
        delete m;
        return nullptr;
    }
    log("depth model " + prec + " " + std::to_string(mw) + "x" + std::to_string(mh) + " opened on CPU");
    gDepthMW = mw, gDepthMH = mh;
    return gDepth = m;
}

struct Image {
    OfxPropertySetHandle handle = nullptr;
    char* data = nullptr;
    OfxRectI bounds{};
    int rowBytes = 0;
    bool floatRGBA = false;
};

bool fetchImage(OfxImageEffectHandle effect, const char* clipName, OfxTime time, Image& img) {
    OfxImageClipHandle clip = nullptr;
    if (gFx->clipGetHandle(effect, clipName, &clip, nullptr) != kOfxStatOK) return false;
    if (gFx->clipGetImage(clip, time, nullptr, &img.handle) != kOfxStatOK) return false;
    void* ptr = nullptr;
    gProp->propGetPointer(img.handle, kOfxImagePropData, 0, &ptr);
    img.data = static_cast<char*>(ptr);
    gProp->propGetIntN(img.handle, kOfxImagePropBounds, 4, &img.bounds.x1);
    gProp->propGetInt(img.handle, kOfxImagePropRowBytes, 0, &img.rowBytes);
    char* depth = nullptr;
    char* comps = nullptr;
    gProp->propGetString(img.handle, kOfxImageEffectPropPixelDepth, 0, &depth);
    gProp->propGetString(img.handle, kOfxImageEffectPropComponents, 0, &comps);
    img.floatRGBA = depth && comps && !strcmp(depth, kOfxBitDepthFloat) && !strcmp(comps, kOfxImageComponentRGBA);
    return img.data != nullptr;
}

float* pixel(const Image& img, int x, int y) {
    return reinterpret_cast<float*>(img.data + (ptrdiff_t)(y - img.bounds.y1) * img.rowBytes) + (ptrdiff_t)(x - img.bounds.x1) * 4;
}

void copyWindow(const Image& src, const Image& dst, const OfxRectI& w) {
    for (int y = w.y1; y < w.y2; ++y)
        for (int x = w.x1; x < w.x2; ++x) std::copy_n(pixel(src, x, y), 4, pixel(dst, x, y));
}

enum class Kind { Probe, Depth };

// Probe: runs invert.onnx on the render window.
bool renderProbe(const Image& src, const Image& dst, const OfxRectI& win) {
    const int w = win.x2 - win.x1, h = win.y2 - win.y1;
    const size_t plane = (size_t)w * h;
    std::vector<float> in(plane * 3), out;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            const float* p = pixel(src, win.x1 + x, win.y1 + y);
            const size_t i = (size_t)y * w + x;
            in[i] = p[0], in[plane + i] = p[1], in[2 * plane + i] = p[2];
        }
    std::string err;
    {
        std::lock_guard<std::mutex> lock(gOrtMutex);
        OnnxModel* m = ensureInvert();
        if (!m || !m->run(in, 3, h, w, out, err)) {
            if (!err.empty()) log("PROBE RUN FAILED: " + err);
            return false;
        }
    }
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            float* d = pixel(dst, win.x1 + x, win.y1 + y);
            const size_t i = (size_t)y * w + x;
            d[0] = out[i], d[1] = out[plane + i], d[2] = out[2 * plane + i];
            d[3] = pixel(src, win.x1 + x, win.y1 + y)[3];
        }
    return true;
}

// Depth: whole source frame -> depth map (grey, near = white), written into the render window.
bool renderDepth(const Image& src, const Image& dst, const OfxRectI& win) {
    using Clock = std::chrono::steady_clock;
    auto msSince = [](Clock::time_point a) { return std::chrono::duration<double, std::milli>(Clock::now() - a).count(); };
    const int w = src.bounds.x2 - src.bounds.x1, h = src.bounds.y2 - src.bounds.y1;
    if (w < 14 || h < 14) return false;
    // OFX rows are bottom-up; the model wants top-down.
    auto rowTop = [&](int yTop) { return (const float*)pixel(src, src.bounds.x1, src.bounds.y2 - 1 - yTop); };

    std::vector<float> tensor, raw, out;
    std::vector<int64_t> outShape;
    std::string err;
    double tPre = 0, tInf = 0;
    std::string provider;
    {
        std::lock_guard<std::mutex> lock(gOrtMutex);
        static const int shortSide = std::clamp(std::stoi(env("ONNXFX_SHORT", "518")), 140, 1022);
        int mw, mh;
        depth::modelSize(w, h, shortSide, mw, mh);
        OnnxModel* m = ensureDepth(mw, mh);
        if (!m) return false;
        provider = m->provider();
        auto t0 = Clock::now();
        depth::preprocess(rowTop, w, h, mw, mh, tensor);
        tPre = msSince(t0);
        auto t1 = Clock::now();
        if (!m->runRaw(tensor.data(), {1, 3, mh, mw}, raw, outShape, err)) {
            log("DEPTH RUN FAILED: " + err);
            return false;
        }
        tInf = msSince(t1);
    }
    auto t2 = Clock::now();
    depth::postprocess(raw, (int)outShape[2], (int)outShape[1], w, h, out);
    for (int y = win.y1; y < win.y2; ++y) {
        const float* row = &out[(size_t)(src.bounds.y2 - 1 - y) * w];
        for (int x = win.x1; x < win.x2; ++x) {
            float* d = pixel(dst, x, y);
            d[0] = d[1] = d[2] = row[x - src.bounds.x1];
            d[3] = 1.0f;
        }
    }
    static int frames = 0;
    if (++frames <= 10 || frames % 100 == 0) {
        char buf[256];
        snprintf(buf, sizeof(buf), "depth frame %d: %dx%d via %s, model %lldx%lld | pre %.1f ms, inference %.1f ms, post %.1f ms",
                 frames, w, h, provider.c_str(), outShape[2], outShape[1], tPre, tInf, msSince(t2));
        log(buf);
    }
    return true;
}

OfxStatus render(Kind kind, OfxImageEffectHandle effect, OfxPropertySetHandle inArgs) {
    OfxTime time = 0;
    OfxRectI win{};
    gProp->propGetDouble(inArgs, kOfxPropTime, 0, &time);
    gProp->propGetIntN(inArgs, kOfxImageEffectPropRenderWindow, 4, &win.x1);
    Image src, dst;
    const bool ok = fetchImage(effect, kOfxImageEffectSimpleSourceClipName, time, src) &&
                    fetchImage(effect, kOfxImageEffectOutputClipName, time, dst);
    OfxStatus status = kOfxStatOK;
    if (!ok || !src.floatRGBA || !dst.floatRGBA) {
        log("render: missing image or unsupported format (need float RGBA)");
        status = kOfxStatErrImageFormat;
    } else {
        win.x1 = std::max(win.x1, src.bounds.x1), win.x2 = std::min(win.x2, src.bounds.x2);
        win.y1 = std::max(win.y1, src.bounds.y1), win.y2 = std::min(win.y2, src.bounds.y2);
        if (win.x2 > win.x1 && win.y2 > win.y1) {
            const bool done = kind == Kind::Probe ? renderProbe(src, dst, win) : renderDepth(src, dst, win);
            if (!done) copyWindow(src, dst, win);  // pass-through on any failure
        }
    }
    if (src.handle) gFx->clipReleaseImage(src.handle);
    if (dst.handle) gFx->clipReleaseImage(dst.handle);
    return status;
}

OfxStatus describe(Kind kind, OfxImageEffectHandle effect) {
    OfxPropertySetHandle props = nullptr;
    gFx->getPropertySet(effect, &props);
    gProp->propSetString(props, kOfxPropLabel, 0, kind == Kind::Probe ? "OnnxFX Probe" : "OnnxFX Depth");
    gProp->propSetString(props, kOfxImageEffectPluginPropGrouping, 0, "OnnxFX");
    gProp->propSetString(props, kOfxImageEffectPropSupportedContexts, 0, kOfxImageEffectContextFilter);
    gProp->propSetString(props, kOfxImageEffectPropSupportedContexts, 1, kOfxImageEffectContextGeneral);
    gProp->propSetString(props, kOfxImageEffectPropSupportedPixelDepths, 0, kOfxBitDepthFloat);
    gProp->propSetInt(props, kOfxImageEffectPropSupportsTiles, 0, 0);
    gProp->propSetInt(props, kOfxImageEffectPluginPropSingleInstance, 0, 0);
    gProp->propSetString(props, kOfxImageEffectPluginRenderThreadSafety, 0, kOfxImageEffectRenderFullySafe);
    return kOfxStatOK;
}

OfxStatus describeInContext(OfxImageEffectHandle effect) {
    OfxPropertySetHandle props = nullptr;
    for (const char* name : {kOfxImageEffectSimpleSourceClipName, kOfxImageEffectOutputClipName}) {
        gFx->clipDefine(effect, name, &props);
        gProp->propSetString(props, kOfxImageEffectPropSupportedComponents, 0, kOfxImageComponentRGBA);
        gProp->propSetInt(props, kOfxImageEffectPropSupportsTiles, 0, 0);
    }
    return kOfxStatOK;
}

OfxStatus dispatch(Kind kind, const char* action, const void* handle, OfxPropertySetHandle inArgs) {
    auto effect = (OfxImageEffectHandle)handle;
    if (!strcmp(action, kOfxActionLoad)) {
        if (!gHost) return kOfxStatErrMissingHostFeature;
        gProp = (const OfxPropertySuiteV1*)gHost->fetchSuite(gHost->host, kOfxPropertySuite, 1);
        gFx = (const OfxImageEffectSuiteV1*)gHost->fetchSuite(gHost->host, kOfxImageEffectSuite, 1);
        return (gProp && gFx) ? kOfxStatOK : kOfxStatErrMissingHostFeature;
    }
    if (!strcmp(action, kOfxActionDescribe)) return describe(kind, effect);
    if (!strcmp(action, kOfxImageEffectActionDescribeInContext)) return describeInContext(effect);
    if (!strcmp(action, kOfxImageEffectActionRender)) return render(kind, effect, inArgs);
    // Resolve treats kOfxStatReplyDefault from CreateInstance as "plug-in not available".
    if (!strcmp(action, kOfxActionCreateInstance) || !strcmp(action, kOfxActionDestroyInstance)) return kOfxStatOK;
    return kOfxStatReplyDefault;
}

OfxStatus mainEntry(Kind kind, const char* action, const void* handle, OfxPropertySetHandle inArgs) {
    try {
        OfxStatus st = dispatch(kind, action, handle, inArgs);
        if (!strcmp(action, kOfxActionDescribe))
            log(std::string(kind == Kind::Probe ? "probe" : "depth") + " describe: host=\"" + hostName() + "\" -> " + std::to_string(st));
        return st;
    } catch (const std::exception& e) {
        log(std::string("EXCEPTION in ") + action + ": " + e.what());
        return kOfxStatFailed;
    } catch (...) {
        log(std::string("UNKNOWN EXCEPTION in ") + action);
        return kOfxStatFailed;
    }
}

OfxStatus probeEntry(const char* a, const void* h, OfxPropertySetHandle i, OfxPropertySetHandle) { return mainEntry(Kind::Probe, a, h, i); }
OfxStatus depthEntry(const char* a, const void* h, OfxPropertySetHandle i, OfxPropertySetHandle) { return mainEntry(Kind::Depth, a, h, i); }
void setHost(OfxHost* host) { gHost = host; }

OfxPlugin gPlugins[] = {
    {kOfxImageEffectPluginApi, 1, "com.onnxfx.probe", 0, 2, setHost, probeEntry},
    {kOfxImageEffectPluginApi, 1, "com.onnxfx.depth", 0, 1, setHost, depthEntry},
};

}  // namespace

OfxExport int OfxGetNumberOfPlugins(void) { return 2; }
OfxExport OfxPlugin* OfxGetPlugin(int nth) { return (nth >= 0 && nth < 2) ? &gPlugins[nth] : nullptr; }
