// OnnxFX OpenFX plug-in. Every effect comes from a manifest (docs/manifest.md); there is no
// model-specific code here. Effects are found, in this order, in:
//   1. <bundle>\Contents\Resources\effects\<name>\manifest.json   (shipped with the plug-in)
//   2. %APPDATA%\OnnxFX\effects\<name>\manifest.json              (added by the user; one wrapper folder allowed)
//
// Isolation rules (see docs/host-notes.md):
//  - ONNX Runtime is never touched during the host's plug-in scan. Manifests are plain JSON and
//    are read at scan time; the runtime and the models load on first render.
//  - The runtime is a renamed private copy (onnxfx_ort.dll) loaded by full path, used through the C API only.
//  - The DirectML device is created from our own renamed DirectML (onnxfx_dml.dll), so a host's
//    DirectML.dll is never used.
//  - Every failure falls back (GPU -> CPU -> pass-through) and is logged; the host must never crash.
// Environment overrides for testing (read on first render):
//  ONNXFX_EP=cpu|dml (default dml)   ONNXFX_DEVICE=<DXGI adapter index, default: most VRAM>
//  ONNXFX_SHORT=<override short side for effects that resize by short side>

#include <windows.h>

#include <ShlObj.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cmath>
#include <chrono>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "engine.h"
#include "log.h"
#include "manifest.h"
#include "ofxCore.h"
#include "ofxImageEffect.h"
#include "ofxParam.h"
#include "ofxProperty.h"
#include "ort_loader.h"
#include "processing.h"
#include "temporal.h"

#pragma comment(lib, "shell32.lib")

using namespace onnxfx;
using engine::effects;
using engine::env;
using engine::pluginDir;
using engine::traceOn;
using engine::FrameInfo;

namespace {

constexpr size_t kMaxEffects = 64;  // one entry-point trampoline per effect
const char* const kViewParam = "view";
const char* const kColourParam = "colour";  // 0 = display-encoded input, 1 = linear-light input
const char* const kSmoothParam = "smoothing";  // 0 = off, 1 = light (1 frame each side), 2 = strong (2 frames)
const char* const kClassParam = "class";    // the class or variant popup (EffectManifest::choiceNames)

OfxHost* gHost = nullptr;
const OfxPropertySuiteV1* gProp = nullptr;
const OfxImageEffectSuiteV1* gFx = nullptr;
const OfxParameterSuiteV1* gParam = nullptr;

std::string hostName() {
    char* name = nullptr;
    if (gHost && gProp && gProp->propGetString(gHost->host, kOfxPropName, 0, &name) == kOfxStatOK && name) return name;
    return "?";
}

// Hosts whose float images are linear light by default. Others (Resolve, Fusion, Vegas) pass
// display-encoded values, which is what the models expect.
bool hostIsLinear() {
    std::string n = hostName();
    std::transform(n.begin(), n.end(), n.begin(), [](unsigned char c) { return (char)std::tolower(c); });
    return n.find("natron") != std::string::npos || n.find("nuke") != std::string::npos;
}

// ---------------------------------------------------------------- effect discovery (scan time)

std::deque<std::string> gIds;  // stable storage for OfxPlugin::pluginIdentifier
std::vector<OfxPlugin> gPlugins;
std::once_flag gDiscoverOnce;

OfxStatus mainEntry(size_t index, const char* action, const void* handle, OfxPropertySetHandle inArgs, OfxPropertySetHandle outArgs);

template <size_t... I>
constexpr auto makeEntries(std::index_sequence<I...>) {
    return std::array<OfxPluginEntryPoint*, sizeof...(I)>{
        [](const char* a, const void* h, OfxPropertySetHandle i, OfxPropertySetHandle o) { return mainEntry(I, a, h, i, o); }...};
}
const auto kEntries = makeEntries(std::make_index_sequence<kMaxEffects>{});

void setHost(OfxHost* host) { gHost = host; }

void discover() {
    std::vector<std::wstring> roots = {pluginDir() + L"\\..\\Resources\\effects"};
    wchar_t* appData = nullptr;
    if (SUCCEEDED(SHGetKnownFolderPath(FOLDERID_RoamingAppData, 0, nullptr, &appData))) {
        roots.push_back(std::wstring(appData) + L"\\OnnxFX\\effects");
        CoTaskMemFree(appData);
    }
    DiscoveredEffects found = discoverEffects(roots);
    for (const std::string& p : found.problems) log("effect skipped: " + p);
    if (found.effects.size() > kMaxEffects) {
        log("more than " + std::to_string(kMaxEffects) + " effects found; only the first " + std::to_string(kMaxEffects) + " are loaded");
        found.effects.resize(kMaxEffects);
    }
    engine::setEffects(std::move(found.effects));
    for (size_t i = 0; i < effects().size(); ++i) {
        gIds.push_back("com.onnxfx." + effects()[i].id);
        gPlugins.push_back({kOfxImageEffectPluginApi, 1, gIds.back().c_str(), 0, 3, setHost, kEntries[i]});
        log("effect found: " + effects()[i].id + " (\"" + effects()[i].label + "\") in " + narrow(effects()[i].folder));
    }
}

// ---------------------------------------------------------------- render timing (ONNXFX_TRACE)

std::atomic<int> gInFlight{0};
std::atomic<int64_t> gLastRenderEndUs{0};
int64_t nowUs() {
    return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// ---------------------------------------------------------------- images

struct Image {
    OfxPropertySetHandle handle = nullptr;
    char* data = nullptr;
    OfxRectI bounds{};
    int rowBytes = 0;
    bool floatRGBA = false;
    bool straight = false;  // kOfxImageUnPreMultiplied; OpenFX images are premultiplied unless the host says so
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
    char* premult = nullptr;
    if (gProp->propGetString(img.handle, kOfxImageEffectPropPreMultiplication, 0, &premult) == kOfxStatOK && premult)
        img.straight = !strcmp(premult, kOfxImageUnPreMultiplied);
    return img.data != nullptr;
}

float* pixel(const Image& img, int x, int y) {
    return reinterpret_cast<float*>(img.data + (ptrdiff_t)(y - img.bounds.y1) * img.rowBytes) + (ptrdiff_t)(x - img.bounds.x1) * 4;
}

void copyWindow(const Image& src, const Image& dst, const OfxRectI& w) {
    for (int y = w.y1; y < w.y2; ++y)
        for (int x = w.x1; x < w.x2; ++x) std::copy_n(pixel(src, x, y), 4, pixel(dst, x, y));
}

int choiceParam(OfxImageEffectHandle effect, OfxTime time, const char* name, int def) {
    int v = def;
    OfxParamSetHandle ps = nullptr;
    OfxParamHandle ph = nullptr;
    if (gParam && gFx->getParamSet(effect, &ps) == kOfxStatOK && gParam->paramGetHandle(ps, name, &ph, nullptr) == kOfxStatOK)
        gParam->paramGetValueAtTime(ph, time, &v);
    return v;
}

int viewParam(OfxImageEffectHandle effect, OfxTime time, const EffectManifest& fx) {
    int v = fx.defaultView == EffectManifest::View::Alpha ? 1 : 0;
    OfxParamSetHandle ps = nullptr;
    OfxParamHandle ph = nullptr;
    if (fx.singleResult() && gParam && gFx->getParamSet(effect, &ps) == kOfxStatOK &&
        gParam->paramGetHandle(ps, kViewParam, &ph, nullptr) == kOfxStatOK)
        gParam->paramGetValueAtTime(ph, time, &v);
    return v;
}

// Model result for one source frame (see engine::computeFrame). OFX rows are bottom-up.
bool computeFrame(size_t index, OfxImageEffectHandle effect, OfxTime time, const Image& src, bool linear, int cls, FrameInfo& fi) {
    const int w = src.bounds.x2 - src.bounds.x1, h = src.bounds.y2 - src.bounds.y1;
    return engine::computeFrame(index, (uint64_t)(uintptr_t)effect, time,
                                [&](int yTop) { return (const float*)pixel(src, src.bounds.x1, src.bounds.y2 - 1 - yTop); }, w, h,
                                linear, cls, fi);
}

// Source frame(s) -> model -> result written into the render window.
// linear: the host's pixels are linear light (Input colour = Linear). The model still sees
// display-encoded pixels, and RGB results are decoded back to linear. Single-channel results
// (depth, mattes) are data, not colours, and are written unchanged.
// smooth: temporal smoothing radius in frames (0 = off); see temporal.h.
bool renderEffect(size_t index, OfxImageEffectHandle effect, OfxTime time, const Image& src, const Image& dst, const OfxRectI& win,
                  int view, bool linear, int cls, int smooth) {
    using Clock = std::chrono::steady_clock;
    auto msSince = [](Clock::time_point a) { return std::chrono::duration<double, std::milli>(Clock::now() - a).count(); };
    const EffectManifest& fx = effects()[index];
    const int w = src.bounds.x2 - src.bounds.x1, h = src.bounds.y2 - src.bounds.y1;
    if (w < 8 || h < 8) return false;

    static std::atomic<bool> loggedRates{false};
    if (traceOn() && !loggedRates.exchange(true)) {
        for (const char* clipName : {kOfxImageEffectSimpleSourceClipName, kOfxImageEffectOutputClipName}) {
            OfxImageClipHandle clip = nullptr;
            OfxPropertySetHandle cp = nullptr;
            double rate = -1, unmapped = -1, range[2] = {-1, -1}, unmappedRange[2] = {-1, -1};
            if (gFx->clipGetHandle(effect, clipName, &clip, nullptr) == kOfxStatOK && gFx->clipGetPropertySet(clip, &cp) == kOfxStatOK) {
                gProp->propGetDouble(cp, kOfxImageEffectPropFrameRate, 0, &rate);
                gProp->propGetDouble(cp, kOfxImageEffectPropUnmappedFrameRate, 0, &unmapped);
                gProp->propGetDoubleN(cp, kOfxImageEffectPropFrameRange, 2, range);
                gProp->propGetDoubleN(cp, kOfxImageEffectPropUnmappedFrameRange, 2, unmappedRange);
            }
            char buf[300];
            snprintf(buf, sizeof(buf), "clip %s: frame rate %.3f (unmapped %.3f), frame range %.1f..%.1f (unmapped %.1f..%.1f), render time %.3f",
                     clipName, rate, unmapped, range[0], range[1], unmappedRange[0], unmappedRange[1], time);
            log(buf);
        }
        OfxPropertySetHandle ep = nullptr;
        double rate = -1;
        if (gFx->getPropertySet(effect, &ep) == kOfxStatOK) gProp->propGetDouble(ep, kOfxImageEffectPropFrameRate, 0, &rate);
        log("effect instance frame rate " + std::to_string(rate));
    }
    FrameInfo center;
    if (!computeFrame(index, effect, time, src, linear, cls, center)) return false;
    auto t3 = Clock::now();
    std::vector<float> blended;
    const std::vector<float>* res = &center.result->planes;
    int used = 0, neighboursRun = 0;
    if (smooth > 0) {
        double first = -1e9, last = 1e9;
        OfxImageClipHandle clip = nullptr;
        OfxPropertySetHandle cp = nullptr;
        if (gFx->clipGetHandle(effect, kOfxImageEffectSimpleSourceClipName, &clip, nullptr) == kOfxStatOK &&
            gFx->clipGetPropertySet(clip, &cp) == kOfxStatOK) {
            double range[2] = {first, last};
            if (gProp->propGetDoubleN(cp, kOfxImageEffectPropFrameRange, 2, range) == kOfxStatOK) first = range[0], last = range[1];
        }
        std::vector<FrameInfo> neighbours;
        std::vector<int> offsets;
        for (int k = -smooth; k <= smooth; ++k) {
            if (k == 0 || time + k < first || time + k > last) continue;
            Image img;
            if (!fetchImage(effect, kOfxImageEffectSimpleSourceClipName, time + k, img)) {
                if (img.handle) gFx->clipReleaseImage(img.handle);
                continue;
            }
            FrameInfo fi;
            const bool same = img.floatRGBA && img.bounds.x1 == src.bounds.x1 && img.bounds.x2 == src.bounds.x2 &&
                              img.bounds.y1 == src.bounds.y1 && img.bounds.y2 == src.bounds.y2;
            if (same && computeFrame(index, effect, time + k, img, linear, cls, fi)) {
                neighbours.push_back(std::move(fi));
                offsets.push_back(k);
                neighboursRun += neighbours.back().cached ? 0 : 1;
            }
            gFx->clipReleaseImage(img.handle);
        }
        std::vector<temporal::Sample> samples{{center.result.get(), 0}};
        for (size_t i = 0; i < neighbours.size(); ++i) samples.push_back({neighbours[i].result.get(), offsets[i]});
        used = (int)neighbours.size();
        temporal::blend(samples, smooth, engine::kSmoothSigma, blended);
        res = &blended;
    }
    const double tSmooth = msSince(t3);
    auto t4 = Clock::now();
    std::vector<float> out;
    const temporal::FrameResult& c = *center.result;
    processing::resizeResult(*res, c.ow, c.oh, c.chans, w, h, out);
    // Result coordinates are top-down from the source's top-left; OFX rows are bottom-up.
    const int ox = src.bounds.x1, top = src.bounds.y2 - 1;
    processing::writeResult(out, w, h, win.x1 - ox, win.x2 - ox, top + 1 - win.y2, top + 1 - win.y1, fx, view, linear,
                            [&](int x, int y) { return (const float*)pixel(src, ox + x, top - y); },
                            [&](int x, int y) { return pixel(dst, ox + x, top - y); }, src.straight);
    const int frame = center.frame;
    if ((!center.cached && (frame <= 10 || frame % 100 == 0)) || traceOn()) {
        char buf[420];
        const std::string what = fx.hasChoice() ? " " + fx.choiceLabel() + " \"" + fx.choiceNames()[std::clamp(cls, 0, fx.choiceCount() - 1)] + "\"" : "";
        size_t hits = 0, misses = 0, bytes = 0;
        engine::cacheStats(hits, misses, bytes);
        snprintf(buf, sizeof(buf),
                 "%s t=%.0f: %dx%d %s%s %s, model %dx%d | wait %.1f ms, lookup+pre %.1f ms, inference %.1f ms, post %.1f ms, "
                 "smoothing %d (%d neighbours, %d run) %.1f ms, out %.1f ms | cache %zu hits %zu misses %.0f MB",
                 fx.id.c_str(), time, w, h, linear ? (src.straight ? "linear straight-alpha" : "linear") : (src.straight ? "display straight-alpha" : "display"), what.c_str(),
                 center.cached ? "cached" : ("via " + center.provider).c_str(), center.mw, center.mh, center.tWait, center.tPre,
                 center.tInf, center.tPost, smooth, used, neighboursRun, tSmooth, msSince(t4), hits, misses, bytes / 1048576.0);
        log(buf);
    }
    return true;
}

// ---------------------------------------------------------------- OpenFX actions

OfxStatus render(size_t index, OfxImageEffectHandle effect, OfxPropertySetHandle inArgs) {
    const int64_t t0 = nowUs();
    const int inFlight = ++gInFlight;
    OfxTime time = 0;
    OfxRectI win{};
    gProp->propGetDouble(inArgs, kOfxPropTime, 0, &time);
    gProp->propGetIntN(inArgs, kOfxImageEffectPropRenderWindow, 4, &win.x1);
    const OfxRectI requested = win;
    Image src, dst;
    const bool okSrc = fetchImage(effect, kOfxImageEffectSimpleSourceClipName, time, src);
    const int64_t t1 = nowUs();
    const bool ok = okSrc && fetchImage(effect, kOfxImageEffectOutputClipName, time, dst);
    const int64_t t2 = nowUs();
    OfxStatus status = kOfxStatOK;
    if (!ok || !src.floatRGBA || !dst.floatRGBA) {
        log("render: missing image or unsupported format (need float RGBA)");
        status = kOfxStatErrImageFormat;
    } else {
        win.x1 = std::max(win.x1, src.bounds.x1), win.x2 = std::min(win.x2, src.bounds.x2);
        win.y1 = std::max(win.y1, src.bounds.y1), win.y2 = std::min(win.y2, src.bounds.y2);
        if (win.x2 > win.x1 && win.y2 > win.y1 &&
            !renderEffect(index, effect, time, src, dst, win, viewParam(effect, time, effects()[index]),
                          choiceParam(effect, time, kColourParam, hostIsLinear() ? 1 : 0) == 1,
                          choiceParam(effect, time, kClassParam, effects()[index].defaultClass),
                          std::clamp(choiceParam(effect, time, kSmoothParam, 0), 0, 2)))
            copyWindow(src, dst, win);  // pass-through on any failure
    }
    const int64_t t3 = nowUs();
    if (src.handle) gFx->clipReleaseImage(src.handle);
    if (dst.handle) gFx->clipReleaseImage(dst.handle);
    const int64_t t4 = nowUs();
    --gInFlight;
    const int64_t prevEnd = gLastRenderEndUs.exchange(t4);
    if (traceOn()) {
        double scale[2] = {1, 1};
        int seq = -1, interactive = -1, draft = -1;
        gProp->propGetDoubleN(inArgs, kOfxImageEffectPropRenderScale, 2, scale);
        gProp->propGetInt(inArgs, kOfxImageEffectPropSequentialRenderStatus, 0, &seq);
        gProp->propGetInt(inArgs, kOfxImageEffectPropInteractiveRenderStatus, 0, &interactive);
        gProp->propGetInt(inArgs, kOfxImageEffectPropRenderQualityDraft, 0, &draft);
        char buf[400];
        snprintf(buf, sizeof(buf),
                 "trace %s t=%.0f tid=%lu inflight=%d gap=%.1f | fetch src %.1f, dst %.1f, effect %.1f, release %.1f, total %.1f ms | "
                 "window %dx%d src %dx%d scale %.2f seq %d interactive %d draft %d",
                 effects()[index].id.c_str(), time, GetCurrentThreadId(), inFlight, prevEnd ? (t0 - prevEnd) / 1000.0 : -1.0,
                 (t1 - t0) / 1000.0, (t2 - t1) / 1000.0, (t3 - t2) / 1000.0, (t4 - t3) / 1000.0, (t4 - t0) / 1000.0,
                 requested.x2 - requested.x1, requested.y2 - requested.y1, src.bounds.x2 - src.bounds.x1,
                 src.bounds.y2 - src.bounds.y1, scale[0], seq, interactive, draft);
        log(buf);
    }
    return status;
}

OfxStatus describe(size_t index, OfxImageEffectHandle effect) {
    const EffectManifest& fx = effects()[index];
    OfxPropertySetHandle props = nullptr;
    gFx->getPropertySet(effect, &props);
    gProp->propSetString(props, kOfxPropLabel, 0, fx.label.c_str());
    gProp->propSetString(props, kOfxImageEffectPluginPropGrouping, 0, fx.group.c_str());
    if (!fx.description.empty()) gProp->propSetString(props, kOfxPropPluginDescription, 0, fx.description.c_str());
    gProp->propSetString(props, kOfxImageEffectPropSupportedContexts, 0, kOfxImageEffectContextFilter);
    gProp->propSetString(props, kOfxImageEffectPropSupportedContexts, 1, kOfxImageEffectContextGeneral);
    gProp->propSetString(props, kOfxImageEffectPropSupportedPixelDepths, 0, kOfxBitDepthFloat);
    gProp->propSetInt(props, kOfxImageEffectPropSupportsTiles, 0, 0);
    gProp->propSetInt(props, kOfxImageEffectPluginPropSingleInstance, 0, 0);
    gProp->propSetString(props, kOfxImageEffectPluginRenderThreadSafety, 0, kOfxImageEffectRenderFullySafe);
    gProp->propSetInt(props, kOfxImageEffectPropTemporalClipAccess, 0, 1);  // smoothing reads neighbouring frames
    return kOfxStatOK;
}

OfxStatus describeInContext(size_t index, OfxImageEffectHandle effect) {
    OfxPropertySetHandle props = nullptr;
    for (const char* name : {kOfxImageEffectSimpleSourceClipName, kOfxImageEffectOutputClipName}) {
        gFx->clipDefine(effect, name, &props);
        gProp->propSetString(props, kOfxImageEffectPropSupportedComponents, 0, kOfxImageComponentRGBA);
        gProp->propSetInt(props, kOfxImageEffectPropSupportsTiles, 0, 0);
        if (!strcmp(name, kOfxImageEffectSimpleSourceClipName)) gProp->propSetInt(props, kOfxImageEffectPropTemporalClipAccess, 0, 1);
    }
    const EffectManifest& fx = effects()[index];
    OfxParamSetHandle params = nullptr;
    if (fx.hasChoice() && gParam && gFx->getParamSet(effect, &params) == kOfxStatOK &&
        gParam->paramDefine(params, kOfxParamTypeChoice, kClassParam, &props) == kOfxStatOK) {
        const std::string label = fx.choiceLabel();  // the host copies property strings
        gProp->propSetString(props, kOfxPropLabel, 0, label.c_str());
        gProp->propSetString(props, kOfxParamPropHint, 0,
                             fx.isClasses() ? "Which of the model's classes to show, as its probability (0 to 1)." : "Which model to use.");
        const std::vector<std::string> names = fx.choiceNames();
        for (size_t i = 0; i < names.size(); ++i) gProp->propSetString(props, kOfxParamPropChoiceOption, (int)i, names[i].c_str());
        gProp->propSetInt(props, kOfxParamPropDefault, 0, fx.defaultClass);
        gProp->propSetInt(props, kOfxParamPropAnimates, 0, 0);
    }
    if (fx.singleResult() && gParam && (params || gFx->getParamSet(effect, &params) == kOfxStatOK) &&
        gParam->paramDefine(params, kOfxParamTypeChoice, kViewParam, &props) == kOfxStatOK) {
        gProp->propSetString(props, kOfxPropLabel, 0, "Output");
        gProp->propSetString(props, kOfxParamPropHint, 0, "Grey: the model's result as a grey image. Cut-out: the source, with the result as its alpha.");
        gProp->propSetString(props, kOfxParamPropChoiceOption, 0, "Grey");
        gProp->propSetString(props, kOfxParamPropChoiceOption, 1, "Cut-out (alpha)");
        gProp->propSetInt(props, kOfxParamPropDefault, 0, fx.defaultView == EffectManifest::View::Alpha ? 1 : 0);
        gProp->propSetInt(props, kOfxParamPropAnimates, 0, 0);
    }
    if (gParam && (params || gFx->getParamSet(effect, &params) == kOfxStatOK) &&
        gParam->paramDefine(params, kOfxParamTypeChoice, kColourParam, &props) == kOfxStatOK) {
        gProp->propSetString(props, kOfxPropLabel, 0, "Input colour");
        gProp->propSetString(props, kOfxParamPropHint, 0,
                             "How the host passes pixels. Display: sRGB / Rec.709 encoded (DaVinci Resolve). "
                             "Linear: linear light (Natron, Nuke). The model always sees display-encoded pixels.");
        gProp->propSetString(props, kOfxParamPropChoiceOption, 0, "Display (sRGB / Rec.709)");
        gProp->propSetString(props, kOfxParamPropChoiceOption, 1, "Linear");
        gProp->propSetInt(props, kOfxParamPropDefault, 0, hostIsLinear() ? 1 : 0);
        gProp->propSetInt(props, kOfxParamPropAnimates, 0, 0);
    }
    if (gParam && (params || gFx->getParamSet(effect, &params) == kOfxStatOK) &&
        gParam->paramDefine(params, kOfxParamTypeChoice, kSmoothParam, &props) == kOfxStatOK) {
        gProp->propSetString(props, kOfxPropLabel, 0, "Temporal smoothing");
        gProp->propSetString(props, kOfxParamPropHint, 0,
                             "Reduces flicker by averaging each frame's result with its neighbours' where the picture did not move. "
                             "Light: 1 frame each side. Strong: 2 frames each side. Costs extra model runs when frames are not "
                             "rendered in order (scrubbing); in-order playback and export reuse each frame's result.");
        gProp->propSetString(props, kOfxParamPropChoiceOption, 0, "Off");
        gProp->propSetString(props, kOfxParamPropChoiceOption, 1, "Light (1 frame each side)");
        gProp->propSetString(props, kOfxParamPropChoiceOption, 2, "Strong (2 frames each side)");
        gProp->propSetInt(props, kOfxParamPropDefault, 0, 0);
        gProp->propSetInt(props, kOfxParamPropAnimates, 0, 0);
    }
    return kOfxStatOK;
}

// Smoothing needs the source frames around the one being rendered.
OfxStatus framesNeeded(OfxImageEffectHandle effect, OfxPropertySetHandle inArgs, OfxPropertySetHandle outArgs) {
    OfxTime time = 0;
    gProp->propGetDouble(inArgs, kOfxPropTime, 0, &time);
    const int r = std::clamp(choiceParam(effect, time, kSmoothParam, 0), 0, 2);
    if (r == 0 || !outArgs) return kOfxStatReplyDefault;
    const std::string prop = std::string("OfxImageClipPropFrameRange_") + kOfxImageEffectSimpleSourceClipName;
    gProp->propSetDouble(outArgs, prop.c_str(), 0, time - r);
    gProp->propSetDouble(outArgs, prop.c_str(), 1, time + r);
    return kOfxStatOK;
}

OfxStatus dispatch(size_t index, const char* action, const void* handle, OfxPropertySetHandle inArgs, OfxPropertySetHandle outArgs) {
    auto effect = (OfxImageEffectHandle)handle;
    if (!strcmp(action, kOfxActionLoad)) {
        if (!gHost) return kOfxStatErrMissingHostFeature;
        gProp = (const OfxPropertySuiteV1*)gHost->fetchSuite(gHost->host, kOfxPropertySuite, 1);
        gFx = (const OfxImageEffectSuiteV1*)gHost->fetchSuite(gHost->host, kOfxImageEffectSuite, 1);
        gParam = (const OfxParameterSuiteV1*)gHost->fetchSuite(gHost->host, kOfxParameterSuite, 1);
        return (gProp && gFx) ? kOfxStatOK : kOfxStatErrMissingHostFeature;
    }
    if (!strcmp(action, kOfxActionDescribe)) return describe(index, effect);
    if (!strcmp(action, kOfxImageEffectActionDescribeInContext)) return describeInContext(index, effect);
    if (!strcmp(action, kOfxImageEffectActionRender)) return render(index, effect, inArgs);
    if (!strcmp(action, kOfxImageEffectActionGetFramesNeeded)) return framesNeeded(effect, inArgs, outArgs);
    // Resolve treats kOfxStatReplyDefault from CreateInstance as "plug-in not available".
    if (!strcmp(action, kOfxActionCreateInstance) || !strcmp(action, kOfxActionDestroyInstance)) return kOfxStatOK;
    return kOfxStatReplyDefault;
}

OfxStatus mainEntry(size_t index, const char* action, const void* handle, OfxPropertySetHandle inArgs, OfxPropertySetHandle outArgs) {
    if (index >= effects().size()) return kOfxStatErrFatal;
    try {
        OfxStatus st = dispatch(index, action, handle, inArgs, outArgs);
        if (!strcmp(action, kOfxActionDescribe))
            log(effects()[index].id + " describe: host=\"" + hostName() + "\" -> " + std::to_string(st));
        return st;
    } catch (const std::exception& e) {
        log(std::string("EXCEPTION in ") + action + ": " + e.what());
        return kOfxStatFailed;
    } catch (...) {
        log(std::string("UNKNOWN EXCEPTION in ") + action);
        return kOfxStatFailed;
    }
}

}  // namespace

OfxExport int OfxGetNumberOfPlugins(void) {
    try {
        std::call_once(gDiscoverOnce, discover);
    } catch (...) {
        log("effect discovery failed");
    }
    return (int)gPlugins.size();
}

OfxExport OfxPlugin* OfxGetPlugin(int nth) {
    OfxGetNumberOfPlugins();
    return (nth >= 0 && nth < (int)gPlugins.size()) ? &gPlugins[nth] : nullptr;
}
