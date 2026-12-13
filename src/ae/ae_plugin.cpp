// OnnxFX for After Effects and Premiere Pro: one .aex with the bundled effects plus four
// "OnnxFX Custom N" effects that show user models (a manifest with "adobe_slot": N, in the plug-in's
// effects folder or %APPDATA%\OnnxFX\effects). Everything model-related is in the shared engine
// (engine.h); this file converts AE pixels and parameters.
//
// Layout of the installed folder (any folder AE / Premiere scan, e.g. ...\MediaCore\OnnxFX):
//   OnnxFX.aex, onnxfx_ort.bin, onnxfx_dml.bin (the runtime DLLs, renamed so that Premiere Pro's
//   plug-in scan, which loads every .dll, leaves them alone), effects\<name>\manifest.json + models
//
// Classic (non-SmartFX) render path, 8 and 16 bits per channel: it is the path Premiere Pro
// supports, so one code path serves both hosts. AE pixels are straight-alpha ARGB.
// Isolation rules are the OpenFX plug-in's (see plugin.cpp): the runtime loads on first render
// from our renamed copies, and every failure passes the source through.
#include "AEConfig.h"

#include <windows.h>
#include <shlobj.h>

#include "AE_Effect.h"
#include "AE_EffectCB.h"
#include "AE_Macros.h"
#include "Param_Utils.h"
#include "entry.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <memory>
#include <mutex>
#include <thread>
#include <string>
#include <vector>

#include "engine.h"
#include "log.h"
#include "manifest.h"
#include "processing.h"
#include "tracker.h"

using namespace onnxfx;

namespace {

// One slot per AE effect. The PiPL (onnxfx_ae.r) lists the same names and entry points.
// custom > 0: filled by the manifest whose "adobe_slot" is that number.
struct Slot {
    const char* manifestId;
    const char* name;
    const char* matchName;
    const char* entry;
    int custom = 0;
};
constexpr std::array<Slot, 15> kSlots = {{
    {"depth", "OnnxFX Depth", "OnnxFX Depth", "EntryDepth"},
    {"matte", "OnnxFX Person Matte", "OnnxFX Person Matte", "EntryMatte"},
    {"selfie-parts", "OnnxFX Selfie Parts", "OnnxFX Selfie Parts", "EntrySelfie"},
    {"line-art", "OnnxFX Line Art", "OnnxFX Line Art", "EntryLineArt"},
    {"object-matte", "OnnxFX Object Matte", "OnnxFX Object Matte", "EntryObject"},
    {"style", "OnnxFX Style", "OnnxFX Style", "EntryStyle"},
    {"edges", "OnnxFX Edges", "OnnxFX Edges", "EntryEdges"},
    {"sky-matte", "OnnxFX Sky Matte", "OnnxFX Sky Matte", "EntrySky"},
    {nullptr, "OnnxFX Custom 1", "OnnxFX Custom 1", "EntryCustom1", 1},
    {nullptr, "OnnxFX Custom 2", "OnnxFX Custom 2", "EntryCustom2", 2},
    {nullptr, "OnnxFX Custom 3", "OnnxFX Custom 3", "EntryCustom3", 3},
    {nullptr, "OnnxFX Custom 4", "OnnxFX Custom 4", "EntryCustom4", 4},
    {"remove", "OnnxFX Remove", "OnnxFX Remove", "EntryRemove"},  // appended: slot numbers above stay
    {"upscale", "OnnxFX Upscale", "OnnxFX Upscale", "EntryUpscale"},
    {"track", "OnnxFX Track Matte", "OnnxFX Track Matte", "EntryTrack"},
}};
constexpr A_u_long kVersion = PF_VERSION(0, 1, 0, PF_Stage_RELEASE, 1);  // matches AE_Effect_Version in the PiPL
constexpr PF_OutFlags kOutFlags = PF_OutFlag_DEEP_COLOR_AWARE | PF_OutFlag_WIDE_TIME_INPUT;
constexpr PF_OutFlags2 kOutFlags2 = PF_OutFlag2_SUPPORTS_THREADED_RENDERING;

// Parameter disk ids: never change them, saved projects refer to them.
enum ParamId { kIdClass = 1, kIdView = 2, kIdColour = 3, kIdSmooth = 4, kIdBoxTL = 5, kIdBoxBR = 6, kIdKey = 7, kIdSetKey = 8 };

std::once_flag gDiscoverOnce;
std::array<int, kSlots.size()> gIndex;  // slot -> engine effect index, -1 if its manifest is missing

void discover() {
    gIndex.fill(-1);
    engine::setRuntimeFiles(L"onnxfx_ort.bin", L"onnxfx_dml.bin");
    std::vector<std::wstring> roots = {engine::pluginDir() + L"\\effects"};
    wchar_t* appData = nullptr;
    if (SUCCEEDED(SHGetKnownFolderPath(FOLDERID_RoamingAppData, 0, nullptr, &appData))) {
        roots.push_back(std::wstring(appData) + L"\\OnnxFX\\effects");
        CoTaskMemFree(appData);
    }
    DiscoveredEffects found = discoverEffects(roots);
    for (const std::string& p : found.problems) log("effect skipped: " + p);
    std::vector<EffectManifest> mine;
    for (size_t s = 0; s < kSlots.size(); ++s) {
        const Slot& slot = kSlots[s];
        for (auto& fx : found.effects) {
            const bool match = slot.custom ? fx.adobeSlot == slot.custom : fx.id == slot.manifestId;
            if (!match) continue;
            if (gIndex[s] >= 0) {  // two user manifests claim the same custom slot
                log(std::string("AE effect ") + slot.name + ": " + fx.id + " also has adobe_slot " + std::to_string(slot.custom) +
                    "; keeping " + mine[gIndex[s]].id);
                continue;
            }
            gIndex[s] = (int)mine.size();
            mine.push_back(fx);
            log(std::string("AE effect ") + slot.name + ": " + fx.id + " in " + narrow(fx.folder));
        }
        if (gIndex[s] < 0 && !slot.custom) log(std::string("AE effect ") + slot.name + ": manifest \"" + slot.manifestId + "\" NOT FOUND");
    }
    engine::setEffects(std::move(mine));
}

const EffectManifest* manifest(int slot) {
    std::call_once(gDiscoverOnce, discover);
    return gIndex[slot] < 0 ? nullptr : &engine::effects()[gIndex[slot]];
}

// Parameter indices for a slot (0 is the input layer); -1 = not present.
struct Layout {
    int cls = -1, view = -1, colour = -1, smooth = -1, count = 1;
    int boxTL = -1, boxBR = -1, key = -1, setKey = -1;  // Track Matte
};
Layout layout(int slot) {
    const EffectManifest* fx = manifest(slot);
    Layout l;
    if (kSlots[slot].custom) {  // fixed, whatever model fills the slot, so saved projects keep working
        l.cls = 1, l.view = 2, l.colour = 3, l.smooth = 4, l.count = 5;
        return l;
    }
    if (fx && fx->hasChoice()) l.cls = l.count++;
    if (!fx || fx->singleResult()) l.view = l.count++;
    l.colour = l.count++;
    if (fx && fx->isTracker()) {
        l.boxTL = l.count++, l.boxBR = l.count++, l.key = l.count++, l.setKey = l.count++;
        return l;
    }
    l.smooth = l.count++;
    return l;
}

// ---------------------------------------------------------------- commands

PF_Err about(PF_InData* in_data, PF_OutData* out_data, int slot) {
    const EffectManifest* fx = manifest(slot);
    std::string shows;
    if (kSlots[slot].custom)
        shows = fx ? "\rShows: " + fx->label + " (" + fx->id + ")"
                   : "\rNo model: give a manifest \"adobe_slot\": " + std::to_string(kSlots[slot].custom) + " (see docs/manifest.md)";
    snprintf(out_data->return_msg, sizeof(out_data->return_msg), "%s 0.1.0%s\rAI vision models as effects. Apache-2.0.\rgithub.com/VFXING/OnnxFX",
             kSlots[slot].name, shows.c_str());
    return PF_Err_NONE;
}

PF_Err globalSetup(PF_OutData* out_data, int slot) {
    manifest(slot);  // reads the manifests (plain JSON); the runtime loads on first render
    out_data->my_version = kVersion;
    out_data->out_flags = kOutFlags;
    out_data->out_flags2 = kOutFlags2;
    return PF_Err_NONE;
}

PF_Err paramsSetup(PF_InData* in_data, PF_OutData* out_data, int slot) {
    const EffectManifest* fx = manifest(slot);
    const Layout l = layout(slot);
    PF_ParamDef def;
    static std::array<std::string, kSlots.size()> classNames, choiceLabels;  // must outlive the call
    if (l.cls >= 0) {
        std::string& names = classNames[slot];
        names.clear();
        std::vector<std::string> list = fx && fx->hasChoice() ? fx->choiceNames() : std::vector<std::string>{"Default"};
        for (size_t i = 0; i < list.size(); ++i) {
            std::string n = list[i];
            if (!n.empty()) n[0] = (char)toupper((unsigned char)n[0]);
            names += (i ? "|" : "") + n;
        }
        // A custom slot's popup keeps one name, whatever model fills it.
        choiceLabels[slot] = kSlots[slot].custom ? "Class / style" : fx->choiceLabel();
        AEFX_CLR_STRUCT(def);
        PF_ADD_POPUP(choiceLabels[slot].c_str(), (A_short)list.size(), (A_short)((fx && fx->hasChoice() ? fx->defaultClass : 0) + 1),
                     names.c_str(), kIdClass);
    }
    if (l.view >= 0) {
        AEFX_CLR_STRUCT(def);
        PF_ADD_POPUP("Output", 2, (fx && fx->defaultView == EffectManifest::View::Alpha) ? 2 : 1, "Grey|Cut-out (alpha)", kIdView);
    }
    AEFX_CLR_STRUCT(def);
    PF_ADD_POPUP("Input colour", 2, 1, "Display (sRGB / Rec.709)|Linear", kIdColour);
    if (l.boxTL >= 0) {  // Track Matte: a box on the key frame (layer pixels), the key frame and a button
        AEFX_CLR_STRUCT(def);
        PF_ADD_POINT("Box top left", 35, 35, false, kIdBoxTL);
        AEFX_CLR_STRUCT(def);
        PF_ADD_POINT("Box bottom right", 65, 65, false, kIdBoxBR);
        PF_ADD_FLOAT_SLIDERX("Key frame", 0, 1000000, 0, 1000, 0, PF_Precision_INTEGER, 0, 0, kIdKey);
        PF_ADD_BUTTON("Key frame", "Use current frame", 0, PF_ParamFlag_SUPERVISE, kIdSetKey);
    }
    if (l.smooth >= 0) {
        AEFX_CLR_STRUCT(def);
        PF_ADD_POPUP("Temporal smoothing", 3, 1, "Off|Light (1 frame each side)|Strong (2 frames each side)", kIdSmooth);
    }
    out_data->num_params = l.count;
    return PF_Err_NONE;
}

// Host world -> float RGBA, top-down (AE rows are top-down already).
void toFloat(const PF_EffectWorld& wld, std::vector<float>& buf) {
    const int w = wld.width, h = wld.height;
    buf.resize((size_t)w * h * 4);
    const bool deep = PF_WORLD_IS_DEEP(&wld);
    processing::parallelFor(h, [&](int b, int e) {
        for (int y = b; y < e; ++y) {
            const char* row = (const char*)wld.data + (ptrdiff_t)y * wld.rowbytes;
            float* o = &buf[(size_t)y * w * 4];
            if (deep) {
                const PF_Pixel16* p = (const PF_Pixel16*)row;
                for (int x = 0; x < w; ++x, o += 4)
                    o[0] = p[x].red / 32768.0f, o[1] = p[x].green / 32768.0f, o[2] = p[x].blue / 32768.0f, o[3] = p[x].alpha / 32768.0f;
            } else {
                const PF_Pixel8* p = (const PF_Pixel8*)row;
                for (int x = 0; x < w; ++x, o += 4)
                    o[0] = p[x].red / 255.0f, o[1] = p[x].green / 255.0f, o[2] = p[x].blue / 255.0f, o[3] = p[x].alpha / 255.0f;
            }
        }
    });
}

void fromFloat(const std::vector<float>& buf, PF_EffectWorld& wld) {
    const int w = wld.width, h = wld.height;
    const bool deep = PF_WORLD_IS_DEEP(&wld);
    processing::parallelFor(h, [&](int b, int e) {
        for (int y = b; y < e; ++y) {
            char* row = (char*)wld.data + (ptrdiff_t)y * wld.rowbytes;
            const float* i = &buf[(size_t)y * w * 4];
            if (deep) {
                auto q = [](float v) { return (A_u_short)std::lround(std::clamp(v, 0.0f, 1.0f) * 32768.0f); };
                PF_Pixel16* p = (PF_Pixel16*)row;
                for (int x = 0; x < w; ++x, i += 4) p[x].red = q(i[0]), p[x].green = q(i[1]), p[x].blue = q(i[2]), p[x].alpha = q(i[3]);
            } else {
                auto q = [](float v) { return (A_u_char)std::lround(std::clamp(v, 0.0f, 1.0f) * 255.0f); };
                PF_Pixel8* p = (PF_Pixel8*)row;
                for (int x = 0; x < w; ++x, i += 4) p[x].red = q(i[0]), p[x].green = q(i[1]), p[x].blue = q(i[2]), p[x].alpha = q(i[3]);
            }
        }
    });
}

// A world's rows converted to float RGBA on first use, from any thread. A neighbour whose result is
// cached only needs the rows its thumbnail reads (every second one); the rest are never converted.
class LazyRows {
public:
    explicit LazyRows(const PF_EffectWorld& wld)
        : wld_(wld), w_(wld.width), deep_(PF_WORLD_IS_DEEP(&wld)), buf_(new float[(size_t)wld.width * wld.height * 4]),
          state_(new std::atomic<uint8_t>[wld.height]) {
        for (int y = 0; y < wld.height; ++y) state_[y].store(0, std::memory_order_relaxed);
    }
    const float* row(int y) {
        float* o = &buf_[(size_t)y * w_ * 4];
        uint8_t st = state_[y].load(std::memory_order_acquire);
        if (st == 2) return o;
        if (st == 0 && state_[y].compare_exchange_strong(st, 1, std::memory_order_acq_rel)) {
            const char* r = (const char*)wld_.data + (ptrdiff_t)y * wld_.rowbytes;
            if (deep_) {
                const PF_Pixel16* p = (const PF_Pixel16*)r;
                for (int x = 0; x < w_; ++x)
                    o[x * 4] = p[x].red / 32768.0f, o[x * 4 + 1] = p[x].green / 32768.0f, o[x * 4 + 2] = p[x].blue / 32768.0f,
                              o[x * 4 + 3] = p[x].alpha / 32768.0f;
            } else {
                const PF_Pixel8* p = (const PF_Pixel8*)r;
                for (int x = 0; x < w_; ++x)
                    o[x * 4] = p[x].red / 255.0f, o[x * 4 + 1] = p[x].green / 255.0f, o[x * 4 + 2] = p[x].blue / 255.0f,
                              o[x * 4 + 3] = p[x].alpha / 255.0f;
            }
            state_[y].store(2, std::memory_order_release);
            return o;
        }
        while (state_[y].load(std::memory_order_acquire) != 2) std::this_thread::yield();
        return o;
    }

private:
    const PF_EffectWorld& wld_;
    const int w_;
    const bool deep_;
    std::unique_ptr<float[]> buf_;  // not zero-filled: every row is written before it is read
    std::unique_ptr<std::atomic<uint8_t>[]> state_;
};

int popup(PF_ParamDef* params[], int index, int def) { return index >= 0 ? params[index]->u.pd.value - 1 : def; }

// Track Matte: the tracker's matte (tracking from the key frame first if needed). Frames are in
// layer time; the box is in layer pixels at the render's downsampling, as AE gives point values.
bool renderTrack(PF_InData* in_data, PF_ParamDef* params[], PF_LayerDef* output, int slot) {
    const EffectManifest* fx = manifest(slot);
    const PF_EffectWorld& src = params[0]->u.ld;
    const int w = src.width, h = src.height;
    if (!fx || !src.data || w < 8 || h < 8 || output->width != w || output->height != h) return false;
    const size_t index = (size_t)gIndex[slot];
    const Layout l = layout(slot);
    const int view = popup(params, l.view, fx->defaultView == EffectManifest::View::Alpha ? 1 : 0);
    const bool linear = popup(params, l.colour, 0) == 1;
    const A_long step = std::max<A_long>(1, in_data->time_step);
    tracker::Prompt p;
    auto corner = [&](int i, float& x, float& y) {
        x = std::clamp((float)FIX_2_FLOAT(params[i]->u.td.x_value) / w, 0.0f, 1.0f);
        y = std::clamp((float)FIX_2_FLOAT(params[i]->u.td.y_value) / h, 0.0f, 1.0f);
    };
    corner(l.boxTL, p.x0, p.y0);
    corner(l.boxBR, p.x1, p.y1);
    const int key = (int)std::lround(params[l.key]->u.fs_d.value);
    std::vector<float> rgba;
    toFloat(src, rgba);
    auto fetch = [&](int f, const tracker::UseFn& use) {
        const A_long t = (A_long)f * step;
        if (f < 0 || (in_data->total_time > 0 && t >= in_data->total_time)) return false;
        PF_ParamDef pd;
        AEFX_CLR_STRUCT(pd);
        if (PF_CHECKOUT_PARAM(in_data, 0, t, in_data->time_step, in_data->time_scale, &pd) != PF_Err_NONE) return false;
        const PF_EffectWorld& n = pd.u.ld;
        const bool ok = n.data && n.width >= 8 && n.height >= 8;
        if (ok) {
            LazyRows lazy(n);
            use([&lazy](int y) { return lazy.row(y); }, n.width, n.height);
        }
        PF_CHECKIN_PARAM(in_data, &pd);
        return ok;
    };
    std::vector<float> m, res, out((size_t)w * h * 4);
    tracker::Info info;
    // instance 0: AE has no stable per-instance id in the classic path (see renderEffect).
    if (!tracker::matte(index, 0, key, p, linear, (int)(in_data->current_time / step), [&](int y) { return &rgba[(size_t)y * w * 4]; }, w, h,
                        fetch, [&] { return PF_ABORT(in_data) != PF_Err_NONE; }, m, info))
        return false;
    processing::resizeResult(m, tracker::kMaskRes, tracker::kMaskRes, 1, w, h, res);
    processing::writeResult(res, w, h, 0, w, 0, h, *fx, view, linear, [&](int x, int y) { return &rgba[((size_t)y * w + x) * 4]; },
                            [&](int x, int y) { return &out[((size_t)y * w + x) * 4]; }, /*straight: AE's pixels*/ true);
    fromFloat(out, *output);
    return true;
}

// Track Matte's button: Key frame = the current frame (layer time).
PF_Err userChangedParam(PF_InData* in_data, PF_ParamDef* params[], const PF_UserChangedParamExtra* which, int slot) {
    const Layout l = layout(slot);
    if (!which || l.setKey < 0 || which->param_index != l.setKey) return PF_Err_NONE;
    params[l.key]->u.fs_d.value = (PF_FpLong)(in_data->current_time / std::max<A_long>(1, in_data->time_step));
    params[l.key]->uu.change_flags = PF_ChangeFlag_CHANGED_VALUE;
    log("track: key frame set to " + std::to_string((long long)params[l.key]->u.fs_d.value));
    return PF_Err_NONE;
}

bool renderEffect(PF_InData* in_data, PF_ParamDef* params[], PF_LayerDef* output, int slot) {
    using Clock = std::chrono::steady_clock;
    auto msSince = [](Clock::time_point a) { return std::chrono::duration<double, std::milli>(Clock::now() - a).count(); };
    const auto t0 = Clock::now();
    const EffectManifest* fx = manifest(slot);
    const PF_EffectWorld& src = params[0]->u.ld;
    const int w = src.width, h = src.height;
    if (!fx || !src.data || w < 8 || h < 8 || output->width != w || output->height != h) return false;
    const size_t index = (size_t)gIndex[slot];
    const Layout l = layout(slot);
    const int cls = std::clamp(popup(params, l.cls, fx->defaultClass), 0, std::max(0, fx->choiceCount() - 1));
    const int view = popup(params, l.view, fx->defaultView == EffectManifest::View::Alpha ? 1 : 0);
    const bool linear = popup(params, l.colour, 0) == 1;
    const int smooth = std::clamp(popup(params, l.smooth, 0), 0, 2);
    const double step = std::max<A_long>(1, in_data->time_step);
    auto frameOf = [&](A_long t) { return t / step; };  // layer time in frames, the cache's time

    double tConv = 0, tCheckout = 0, tNbConv = 0, tNbCompute = 0, tFinish = 0, tOut = 0;
    auto tc = Clock::now();
    std::vector<float> rgba;
    toFloat(src, rgba);
    tConv = msSince(tc);
    tc = Clock::now();
    auto rows = [](const std::vector<float>& b, int w) { return [&b, w](int y) { return &b[(size_t)y * w * 4]; }; };
    engine::FrameInfo center;
    // instance 0: AE has no stable per-instance id in the classic path; the cache's source
    // thumbnail check keeps results from different layers apart.
    if (!engine::computeFrame(index, 0, frameOf(in_data->current_time), rows(rgba, w), w, h, linear, cls, center)) return false;

    const double tCenter = msSince(tc);
    std::vector<engine::FrameInfo> nb;
    std::vector<int> offsets;
    nb.reserve(4);
    int runs = 0;
    for (int k = -smooth; k <= smooth; ++k) {
        const A_long t = in_data->current_time + k * in_data->time_step;
        if (k == 0 || t < 0 || (in_data->total_time > 0 && t >= in_data->total_time)) continue;
        PF_ParamDef p;
        AEFX_CLR_STRUCT(p);
        tc = Clock::now();
        const PF_Err ce = PF_CHECKOUT_PARAM(in_data, 0, t, in_data->time_step, in_data->time_scale, &p);
        tCheckout += msSince(tc);
        if (ce != PF_Err_NONE) continue;
        const PF_EffectWorld& n = p.u.ld;
        if (n.data && n.width == w && n.height == h) {
            tc = Clock::now();
            LazyRows lazy(n);
            tNbConv += msSince(tc);
            tc = Clock::now();
            engine::FrameInfo fi;
            if (engine::computeFrame(index, 0, frameOf(t), [&lazy](int y) { return lazy.row(y); }, w, h, linear, cls, fi)) {
                runs += fi.cached ? 0 : 1;
                nb.push_back(std::move(fi));
                offsets.push_back(k);
            }
            tNbCompute += msSince(tc);
        }
        PF_CHECKIN_PARAM(in_data, &p);
    }
    std::vector<std::pair<const engine::FrameInfo*, int>> samples;
    for (size_t i = 0; i < nb.size(); ++i) samples.push_back({&nb[i], offsets[i]});
    tc = Clock::now();
    std::vector<float> res, out((size_t)w * h * 4);
    engine::finish(center, samples, smooth, w, h, res);
    tFinish = msSince(tc);
    tc = Clock::now();
    processing::writeResult(res, w, h, 0, w, 0, h, *fx, view, linear, [&](int x, int y) { return &rgba[((size_t)y * w + x) * 4]; },
                            [&](int x, int y) { return &out[((size_t)y * w + x) * 4]; }, /*straight: AE's pixels*/ true);
    fromFloat(out, *output);
    tOut = msSince(tc);

    if ((!center.cached && (center.frame <= 10 || center.frame % 100 == 0)) || engine::traceOn()) {
        char buf[700];
        size_t hits = 0, misses = 0, bytes = 0;
        engine::cacheStats(hits, misses, bytes);
        snprintf(buf, sizeof(buf),
                 "%s [%s] t=%.0f: %dx%d %d-bit %s, model %dx%d | inference %.1f ms | smoothing %d (%zu neighbours, %d run) | total %.1f ms "
                 "= convert %.1f, frame %.1f (pre %.1f, wait %.1f, post %.1f), neighbours: checkout %.1f, convert %.1f, frame %.1f; "
                 "blend+resize %.1f, write %.1f | cache %zu hits %zu misses %.0f MB",
                 fx->id.c_str(), in_data->appl_id == 'PrMr' ? "Premiere" : "AE", frameOf(in_data->current_time), w, h,
                 PF_WORLD_IS_DEEP(&src) ? 16 : 8, center.cached ? "cached" : ("via " + center.provider).c_str(), center.mw, center.mh,
                 center.tInf, smooth, nb.size(), runs, msSince(t0), tConv, tCenter, center.tPre, center.tWait, center.tPost, tCheckout,
                 tNbConv, tNbCompute, tFinish, tOut, hits, misses, bytes / 1048576.0);
        log(buf);
    }
    return true;
}

PF_Err render(PF_InData* in_data, PF_ParamDef* params[], PF_LayerDef* output, int slot) {
    const EffectManifest* fx = manifest(slot);
    if (fx && fx->isTracker() ? renderTrack(in_data, params, output, slot) : renderEffect(in_data, params, output, slot)) return PF_Err_NONE;
    return PF_COPY(&params[0]->u.ld, output, nullptr, nullptr);  // pass-through on any failure
}

PF_Err effectMain(int slot, PF_Cmd cmd, PF_InData* in_data, PF_OutData* out_data, PF_ParamDef* params[], PF_LayerDef* output,
                  void* extra) {
    try {
        switch (cmd) {
            case PF_Cmd_ABOUT: return about(in_data, out_data, slot);
            case PF_Cmd_GLOBAL_SETUP: return globalSetup(out_data, slot);
            case PF_Cmd_PARAMS_SETUP: return paramsSetup(in_data, out_data, slot);
            case PF_Cmd_RENDER: return render(in_data, params, output, slot);
            case PF_Cmd_USER_CHANGED_PARAM:
                return userChangedParam(in_data, params, static_cast<const PF_UserChangedParamExtra*>(extra), slot);
            default: return PF_Err_NONE;
        }
    } catch (const std::exception& e) {
        log(std::string("AE EXCEPTION in command ") + std::to_string(cmd) + ": " + e.what());
    } catch (...) {
        log("AE UNKNOWN EXCEPTION in command " + std::to_string(cmd));
    }
    if (cmd == PF_Cmd_RENDER && params && params[0] && output) return PF_COPY(&params[0]->u.ld, output, nullptr, nullptr);
    return PF_Err_INTERNAL_STRUCT_DAMAGED;
}

}  // namespace

#define ONNXFX_ENTRY(NAME, SLOT)                                                                                            \
    extern "C" DllExport PF_Err NAME(PF_Cmd cmd, PF_InData* in_data, PF_OutData* out_data, PF_ParamDef* params[],          \
                                     PF_LayerDef* output, void* extra) {                                                   \
        return effectMain(SLOT, cmd, in_data, out_data, params, output, extra);                                                   \
    }
ONNXFX_ENTRY(EntryDepth, 0)
ONNXFX_ENTRY(EntryMatte, 1)
ONNXFX_ENTRY(EntrySelfie, 2)
ONNXFX_ENTRY(EntryLineArt, 3)
ONNXFX_ENTRY(EntryObject, 4)
ONNXFX_ENTRY(EntryStyle, 5)
ONNXFX_ENTRY(EntryEdges, 6)
ONNXFX_ENTRY(EntrySky, 7)
ONNXFX_ENTRY(EntryCustom1, 8)
ONNXFX_ENTRY(EntryCustom2, 9)
ONNXFX_ENTRY(EntryCustom3, 10)
ONNXFX_ENTRY(EntryCustom4, 11)
ONNXFX_ENTRY(EntryRemove, 12)
ONNXFX_ENTRY(EntryUpscale, 13)
ONNXFX_ENTRY(EntryTrack, 14)

extern "C" DllExport PF_Err PluginDataEntryFunction2(PF_PluginDataPtr inPtr, PF_PluginDataCB2 inPluginDataCallBackPtr,
                                                     SPBasicSuite* inSPBasicSuitePtr, const char* inHostName,
                                                     const char* inHostVersion) {
    PF_Err result = PF_Err_INVALID_CALLBACK;
    for (const Slot& s : kSlots) {
        PF_REGISTER_EFFECT_EXT2(inPtr, inPluginDataCallBackPtr, s.name, s.matchName, "OnnxFX", AE_RESERVED_INFO, s.entry,
                                "https://github.com/VFXING/OnnxFX");
        if (result != PF_Err_NONE) return result;
    }
    return result;
}
