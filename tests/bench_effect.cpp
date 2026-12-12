// Runs one effect, described by its manifest, through the same runtime path and processing as the plug-in.
// bench_effect --dir <bundle Win64 dir> --effect <effect folder> --ep cpu|dml [--device N]
//              --image <raw RGBA float32, top-down> --w W --h H [--iters 10] [--out result.f32]
//              [--host-ort <dll>] [--host-dml <dll>] [--legacy 1] [--linear 1] [--class N]
// --host-ort / --host-dml load a host's own copies first, to reproduce e.g. DaVinci Resolve's process.
// --legacy 1 lets ONNX Runtime create the DirectML device itself (the old, host-sensitive path).
// --class N picks the class for segmentation effects (default: the manifest's).
// --linear 1 treats the input as linear light (sRGB-encodes it first), as the plug-in does in Natron and Nuke.
// --out writes the result planes (channels x H x W float32) after normalisation and resizing.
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

    std::vector<float> rgba((size_t)w * h * 4);
    std::ifstream f(get(L"--image"), std::ios::binary);
    if (!f.read((char*)rgba.data(), rgba.size() * sizeof(float))) { printf("FAIL: cannot read image\n"); return 1; }

    OrtRuntime rt;
    if (!loadOrt(dir + L"\\onnxfx_ort.dll", rt, err)) { printf("FAIL: %s\n", err.c_str()); return 1; }
    printf("private ORT %s\n", rt.version.c_str());

    int mw, mh;
    modelInputSize(fx, w, h, mw, mh);
    OpenOptions opt;
    if (fx.pinDims) opt.fixedDims = {{fx.dimBatch, 1}, {fx.dimHeight, mh}, {fx.dimWidth, mw}};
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
    if (!model.open(rt, opt.directML ? fx.modelGpu : fx.modelCpu, opt, err)) { printf("FAIL: open: %s\n", err.c_str()); return 1; }
    printf("provider %s, session create %.0f ms\n", model.provider().c_str(), ms(t0, Clock::now()));

    std::vector<float> tensor, raw, out, frame((size_t)w * h * 4);
    double write = 0;
    std::vector<int64_t> shape;
    double pre = 0, inf = 0, post = 0, first = 0;
    for (int i = 0; i <= iters; ++i) {  // iteration 0 = warm-up
        auto p0 = Clock::now();
        processing::toTensor([&](int y) { return &rgba[(size_t)y * w * 4]; }, w, h, mw, mh, fx, tensor, get(L"--linear") == L"1");
        auto p1 = Clock::now();
        if (!model.runRaw(tensor.data(), fx.inputShape(mw, mh), raw, shape, err)) { printf("FAIL: run: %s\n", err.c_str()); return 1; }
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
    return 0;
}
