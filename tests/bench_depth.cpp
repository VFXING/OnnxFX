// Depth Anything V2 benchmark through the same private-runtime path the plug-in uses.
// bench_depth --dir <bundle Win64 dir> --model <onnx> --ep cpu|dml [--device N]
//             --image <raw RGBA float32, top-down> --w W --h H [--short 518] [--iters 10]
//             [--out depth.f32] [--host-ort <dll>] [--host-dml <dll>]
// --host-ort / --host-dml preload a host's own copies first, simulating DaVinci Resolve's process.
#include <chrono>
#include <cstdio>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#include <windows.h>
#include <psapi.h>

#include "depth.h"
#include "log.h"
#include "ort_loader.h"

using namespace onnxfx;
using Clock = std::chrono::steady_clock;
static double ms(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); }

int wmain(int argc, wchar_t** argv) {
    std::map<std::wstring, std::wstring> a;
    for (int i = 1; i + 1 < argc; i += 2) a[argv[i]] = argv[i + 1];
    auto get = [&](const wchar_t* k, const wchar_t* d = L"") { return a.count(k) ? a[k] : std::wstring(d); };
    const std::wstring dir = get(L"--dir"), ep = get(L"--ep", L"cpu");
    const int w = _wtoi(get(L"--w").c_str()), h = _wtoi(get(L"--h").c_str());
    const int shortSide = _wtoi(get(L"--short", L"518").c_str()), iters = _wtoi(get(L"--iters", L"10").c_str());

    if (a.count(L"--host-ort")) printf("preload host ORT: %s\n", LoadLibraryExW(get(L"--host-ort").c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH) ? "ok" : "FAILED");
    if (a.count(L"--host-dml")) printf("preload host DirectML: %s\n", LoadLibraryExW(get(L"--host-dml").c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH) ? "ok" : "FAILED");
    printf("adapters: %s\n", describeAdapters().c_str());

    std::vector<float> rgba((size_t)w * h * 4);
    std::ifstream f(get(L"--image"), std::ios::binary);
    if (!f.read((char*)rgba.data(), rgba.size() * sizeof(float))) { printf("FAIL: cannot read image\n"); return 1; }

    OrtRuntime rt;
    std::string err;
    if (!loadOrt(dir + L"\\onnxfx_ort.dll", rt, err)) { printf("FAIL: %s\n", err.c_str()); return 1; }
    printf("private ORT %s\n", rt.version.c_str());

    OpenOptions opt;
    opt.directML = (ep == L"dml");
    opt.deviceId = _wtoi(get(L"--device", L"0").c_str());
    if (opt.directML && get(L"--legacy") != L"1") {  // --legacy 1: let ORT create the device itself
        DmlDevice dev;
        if (!createDmlDevice(dir + L"\\onnxfx_dml.dll", opt.deviceId, dev, err)) { printf("FAIL: device: %s\n", err.c_str()); return 1; }
        printf("%s\n", dev.description.c_str());
        opt.dmlDevice = dev.dmlDevice;
        opt.dmlQueue = dev.queue;
    }
    int mw, mh;
    depth::modelSize(w, h, shortSide, mw, mh);
    if (get(L"--static") == L"1") opt.fixedDims = {{"batch_size", 1}, {"height", mh}, {"width", mw}};
    OnnxModel model;
    auto t0 = Clock::now();
    if (!model.open(rt, get(L"--model"), opt, err)) { printf("FAIL: open: %s\n", err.c_str()); return 1; }
    auto t1 = Clock::now();
    printf("provider %s, session create %.0f ms, %s\n", model.provider().c_str(), ms(t0, t1), describeModule(L"DirectML.dll").c_str());

    std::vector<float> tensor, raw, out;
    auto modules = [] {  // every module in the process whose file name contains "directml"
        std::string r;
        HMODULE mods[1024];
        DWORD needed = 0;
        EnumProcessModules(GetCurrentProcess(), mods, sizeof(mods), &needed);
        for (DWORD i = 0; i < needed / sizeof(HMODULE); ++i) {
            wchar_t p[MAX_PATH];
            GetModuleFileNameW(mods[i], p, MAX_PATH);
            std::wstring s = p;
            std::wstring low = s;
            for (auto& c : low) c = towlower(c);
            if (low.find(L"directml") != std::wstring::npos || low.find(L"onnxfx_dml") != std::wstring::npos) r += "\n  " + narrow(s);
        }
        return r.empty() ? std::string("\n  (none)") : r;
    };
    std::vector<int64_t> outShape;
    double pre = 0, inf = 0, post = 0, first = 0;
    for (int i = 0; i <= iters; ++i) {  // iteration 0 = warm-up
        auto p0 = Clock::now();
        depth::preprocess([&](int y) { return &rgba[(size_t)y * w * 4]; }, w, h, mw, mh, tensor);
        auto p1 = Clock::now();
        if (!model.runRaw(tensor.data(), {1, 3, mh, mw}, raw, outShape, err)) { printf("FAIL: run: %s\n", err.c_str()); return 1; }
        auto p2 = Clock::now();
        depth::postprocess(raw, (int)outShape[2], (int)outShape[1], w, h, out);
        auto p3 = Clock::now();
        if (i == 0) { first = ms(p1, p2); continue; }
        pre += ms(p0, p1); inf += ms(p1, p2); post += ms(p2, p3);
    }
    printf("model input %dx%d, output %lldx%lld\n", mw, mh, outShape[2], outShape[1]);
    printf("RESULT %S %s: first run %.0f ms | avg pre %.1f ms, inference %.1f ms, post %.1f ms, total %.1f ms/frame\n",
           get(L"--model").substr(get(L"--model").find_last_of(L"\\/") + 1).c_str(), model.provider().c_str(), first,
           pre / iters, inf / iters, post / iters, (pre + inf + post) / iters);
    printf("DirectML modules in process after inference:%s\n", modules().c_str());
    if (a.count(L"--out")) {
        std::ofstream o(get(L"--out"), std::ios::binary);
        o.write((const char*)out.data(), out.size() * sizeof(float));
    }
    return 0;
}
