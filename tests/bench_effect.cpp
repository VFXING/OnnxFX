// Runs one effect, described by its manifest, through the same runtime path and processing as the plug-in.
// bench_effect --dir <bundle Win64 dir> --effect <effect folder> --ep cpu|dml [--device N]
//              --image <raw RGBA float32, top-down> --w W --h H [--iters 10] [--out result.f32]
//              [--host-ort <dll>] [--host-dml <dll>] [--legacy 1] [--linear 1] [--class N]
// --host-ort / --host-dml load a host's own copies first, to reproduce e.g. DaVinci Resolve's process.
// --legacy 1 lets ONNX Runtime create the DirectML device itself (the old, host-sensitive path).
// --class N picks the class for segmentation effects (default: the manifest's).
// --linear 1 treats the input as linear light (sRGB-encodes it first), as the plug-in does in Natron and Nuke.
// --out writes the result planes (channels x H x W float32) after normalisation and resizing.
// --out-rgba writes what the host would show (RGBA interleaved, premultiplied).
// Sequence mode: --frames N reads N frames from --image (one after another) and renders each with
// --smooth R (0, 1, 2) exactly as the plug-in does, in order or with --order shuffle; --out then
// holds all N results in frame order.
#include <windows.h>
#include <psapi.h>

#include <chrono>
#include <cstdio>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#include "log.h"
#include "manifest.h"
#include "ort_loader.h"
#include "processing.h"
#include "temporal.h"

#include <algorithm>
#include <memory>
#include <numeric>
#include <random>

using namespace onnxfx;
using Clock = std::chrono::steady_clock;
static double ms(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); }

static std::string directmlModules() {
    std::string r;
    HMODULE mods[1024];
    DWORD needed = 0;
    EnumProcessModules(GetCurrentProcess(), mods, sizeof(mods), &needed);
    for (DWORD i = 0; i < needed / sizeof(HMODULE); ++i) {
        wchar_t p[MAX_PATH];
        GetModuleFileNameW(mods[i], p, MAX_PATH);
        std::wstring low = p;
        for (auto& c : low) c = towlower(c);
        if (low.find(L"directml") != std::wstring::npos || low.find(L"onnxfx_dml") != std::wstring::npos) r += "\n  " + narrow(p);
    }
    return r.empty() ? std::string("\n  (none)") : r;
}

int wmain(int argc, wchar_t** argv) {
    std::map<std::wstring, std::wstring> a;
    for (int i = 1; i + 1 < argc; i += 2) a[argv[i]] = argv[i + 1];
    auto get = [&](const wchar_t* k, const wchar_t* d = L"") { return a.count(k) ? a[k] : std::wstring(d); };
    const std::wstring dir = get(L"--dir"), ep = get(L"--ep", L"dml");
    const int w = _wtoi(get(L"--w").c_str()), h = _wtoi(get(L"--h").c_str()), iters = _wtoi(get(L"--iters", L"10").c_str());

    if (a.count(L"--host-ort")) printf("preload host ORT: %s\n", LoadLibraryExW(get(L"--host-ort").c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH) ? "ok" : "FAILED");
    if (a.count(L"--host-dml")) printf("preload host DirectML: %s\n", LoadLibraryExW(get(L"--host-dml").c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH) ? "ok" : "FAILED");

    EffectManifest fx;
    std::string err;
    if (!loadManifest(get(L"--effect"), fx, err)) { printf("FAIL: manifest: %s\n", err.c_str()); return 1; }
    printf("effect %s (%s)\n", fx.id.c_str(), fx.label.c_str());

    const int frames = std::max(1, _wtoi(get(L"--frames", L"1").c_str()));
    std::vector<float> rgba((size_t)w * h * 4 * frames);
    std::ifstream f(get(L"--image"), std::ios::binary);
    if (!f.read((char*)rgba.data(), rgba.size() * sizeof(float))) { printf("FAIL: cannot read image\n"); return 1; }

    OrtRuntime rt;
    if (!loadOrt(dir + L"\\onnxfx_ort.dll", rt, err)) { printf("FAIL: %s\n", err.c_str()); return 1; }
    printf("private ORT %s\n", rt.version.c_str());

    int mw, mh;
    modelInputSize(fx, w, h, mw, mh, fx.variantOf(a.count(L"--class") ? _wtoi(get(L"--class").c_str()) : fx.defaultClass));
    OpenOptions opt;
    if (fx.pinDims) opt.fixedDims = {{fx.dimBatch, 1}, {fx.dimHeight, mh}, {fx.dimWidth, mw}};
    opt.outputName = fx.outputName, opt.outputIndex = fx.outputIndex, opt.maskInput = fx.maskInput;
    opt.directML = (ep == L"dml");
    opt.deviceId = _wtoi(get(L"--device", std::to_wstring(bestAdapterIndex()).c_str()).c_str());
    if (opt.directML && get(L"--legacy") != L"1") {
        DmlDevice dev;
        if (!createDmlDevice(dir + L"\\onnxfx_dml.dll", opt.deviceId, dev, err)) { printf("FAIL: device: %s\n", err.c_str()); return 1; }
        printf("%s\n", dev.description.c_str());
        opt.dmlDevice = dev.dmlDevice;
        opt.dmlQueue = dev.queue;
    }
    OnnxModel model;
    auto t0 = Clock::now();
    const int choice = a.count(L"--class") ? _wtoi(get(L"--class").c_str()) : fx.defaultClass;  // class or variant
    if (!model.open(rt, fx.modelPath(opt.directML, fx.variantOf(choice)), opt, err)) { printf("FAIL: open: %s\n", err.c_str()); return 1; }
    printf("provider %s, session create %.0f ms\n", model.provider().c_str(), ms(t0, Clock::now()));
    printf("%s\n", model.describe().c_str());
    if (int fw, fh; model.fixedInputSize(fx.inputNHWC, fw, fh) && (fw != mw || fh != mh)) {
        printf("model input fixed at %dx%d, using it instead of %dx%d\n", fw, fh, mw, mh);
        mw = fw, mh = fh;
    }

    if (a.count(L"--frames")) {
        const int r = std::clamp(_wtoi(get(L"--smooth", L"0").c_str()), 0, 2);
        const int cls = a.count(L"--class") ? _wtoi(get(L"--class").c_str()) : fx.defaultClass;
        const bool linear = get(L"--linear") == L"1";
        temporal::ResultCache cache((size_t)4 << 30);
        std::vector<int> order(frames);
        std::iota(order.begin(), order.end(), 0);
        if (get(L"--order") == L"shuffle") std::shuffle(order.begin(), order.end(), std::mt19937(12345));
        auto frameRows = [&](int t) { return [&rgba, t, w, h](int y) { return &rgba[((size_t)t * h + y) * w * 4]; }; };
        int runs = 0;
        double total = 0;
        auto compute = [&](int t) -> std::shared_ptr<const temporal::FrameResult> {
            uint64_t key = temporal::mixKey(0, (uint64_t)t);
            for (uint64_t v : {(uint64_t)cls, (uint64_t)mw, (uint64_t)mh, (uint64_t)linear}) key = temporal::mixKey(key, v);
            std::vector<float> thumb;
            temporal::thumbnail(frameRows(t), w, h, thumb);
            float meanDiff, maxDiff;
            if (auto hit = cache.get(key); hit && temporal::sameFrame(hit->thumb, thumb, meanDiff, maxDiff)) return hit;
            std::vector<float> tensor, raw, mask;
            std::vector<int64_t> shape;
            processing::toTensor(frameRows(t), w, h, mw, mh, fx, tensor, linear, fx.maskInput.empty() ? nullptr : &mask);
            if (!model.runRaw(tensor.data(), fx.inputShape(mw, mh), raw, shape, err, mask.empty() ? nullptr : mask.data())) {
                printf("FAIL: run: %s\n", err.c_str());
                exit(1);
            }
            ++runs;
            auto res = std::make_shared<temporal::FrameResult>();
            if (!processing::modelResult(raw, shape, fx, cls, res->ow, res->oh, res->chans, err)) { printf("FAIL: output: %s\n", err.c_str()); exit(1); }
            res->planes = std::move(raw);
            temporal::lumaGuide(frameRows(t), w, h, res->ow, res->oh, res->guide);
            res->thumb = std::move(thumb);
            cache.put(key, res);
            return res;
        };
        std::vector<std::vector<float>> results(frames);
        for (int t : order) {
            auto t0 = Clock::now();
            auto c = compute(t);
            std::vector<float> blended = c->planes;
            if (r > 0) {
                std::vector<std::shared_ptr<const temporal::FrameResult>> keep{c};
                std::vector<temporal::Sample> samples{{c.get(), 0}};
                for (int k = -r; k <= r; ++k) {
                    if (k == 0 || t + k < 0 || t + k >= frames) continue;
                    keep.push_back(compute(t + k));
                    samples.push_back({keep.back().get(), k});
                }
                temporal::blend(samples, r, 0.04f, blended);
            }
            processing::resizeResult(blended, c->ow, c->oh, c->chans, w, h, results[t]);
            total += ms(t0, Clock::now());
        }
        printf("SEQUENCE %s %s: %d frames, smoothing %d, order %s: %d model runs, %.1f ms per frame\n", fx.id.c_str(),
               model.provider().c_str(), frames, r, get(L"--order") == L"shuffle" ? "shuffled" : "in order", runs, total / frames);
        if (a.count(L"--out")) {
            std::ofstream o(get(L"--out"), std::ios::binary);
            for (const auto& res : results) o.write((const char*)res.data(), res.size() * sizeof(float));
        }
        return 0;
    }

    std::vector<float> tensor, raw, out, mask, frame((size_t)w * h * 4);
    double write = 0;
    std::vector<int64_t> shape;
    double pre = 0, inf = 0, post = 0, first = 0;
    for (int i = 0; i <= iters; ++i) {  // iteration 0 = warm-up
        auto p0 = Clock::now();
        processing::toTensor([&](int y) { return &rgba[(size_t)y * w * 4]; }, w, h, mw, mh, fx, tensor, get(L"--linear") == L"1",
                             fx.maskInput.empty() ? nullptr : &mask);
        auto p1 = Clock::now();
        if (!model.runRaw(tensor.data(), fx.inputShape(mw, mh), raw, shape, err, mask.empty() ? nullptr : mask.data())) {
            printf("FAIL: run: %s\n", err.c_str());
            return 1;
        }
        auto p2 = Clock::now();
        if (!processing::fromTensor(raw, shape, fx, w, h, out, err, a.count(L"--class") ? _wtoi(get(L"--class").c_str()) : fx.defaultClass)) { printf("FAIL: output: %s\n", err.c_str()); return 1; }
        auto p3 = Clock::now();
        processing::writeResult(out, w, h, 0, w, 0, h, fx, fx.defaultView == EffectManifest::View::Alpha ? 1 : 0, get(L"--linear") == L"1",
                                [&](int x, int y) { return &rgba[((size_t)y * w + x) * 4]; },
                                [&](int x, int y) { return &frame[((size_t)y * w + x) * 4]; });
        auto p4 = Clock::now();
        if (i == 0) { first = ms(p1, p2); continue; }
        pre += ms(p0, p1), inf += ms(p1, p2), post += ms(p2, p3), write += ms(p3, p4);
    }
    std::string dims;
    for (int64_t d : shape) dims += (dims.empty() ? "" : "x") + std::to_string(d);
    printf("model input %dx%d, output %s\n", mw, mh, dims.c_str());
    printf("RESULT %s %s: first run %.0f ms | avg pre %.1f ms, inference %.1f ms, post %.1f ms, write %.1f ms, total %.1f ms/frame\n",
           fx.id.c_str(), model.provider().c_str(), first, pre / iters, inf / iters, post / iters, write / iters, (pre + inf + post + write) / iters);
    printf("DirectML modules in process after inference:%s\n", directmlModules().c_str());
    if (a.count(L"--out")) {
        std::ofstream o(get(L"--out"), std::ios::binary);
        o.write((const char*)out.data(), out.size() * sizeof(float));
    }
    if (a.count(L"--out-rgba")) {  // what the host would show: RGBA interleaved, premultiplied
        std::ofstream o(get(L"--out-rgba"), std::ios::binary);
        o.write((const char*)frame.data(), frame.size() * sizeof(float));
    }
    return 0;
}
