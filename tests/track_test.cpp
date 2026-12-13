// Runs the object tracker (tracker.h) outside a host, through the same engine as the plug-ins.
//   track_test --effect <effects\track> --frames <f32 RGBA, n frames of w x h> --w W --h H --n N
//              --key K --box x0,y0,x1,y1 [--order forward|shuffle|backward] [--instance I] [--out masks.f32]
// The runtime comes from build\bundle (ONNXFX_EP=cpu runs it on the CPU). --out writes the n mattes
// (256 x 256 floats each). --order shuffle renders the frames in a random order: the mattes must be
// the same as in order, since a frame's matte depends only on the key frame, the box and the source.
#include <windows.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <map>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "engine.h"
#include "log.h"
#include "manifest.h"
#include "tracker.h"

using namespace onnxfx;

int wmain(int argc, wchar_t** argv) {
    std::map<std::wstring, std::wstring> a;
    for (int i = 1; i + 1 < argc; i += 2) a[argv[i]] = argv[i + 1];
    auto get = [&](const wchar_t* k, const wchar_t* d = L"") { return a.count(k) ? a[k] : std::wstring(d); };
    const int w = _wtoi(get(L"--w").c_str()), h = _wtoi(get(L"--h").c_str()), n = _wtoi(get(L"--n").c_str());
    const int key = _wtoi(get(L"--key", L"0").c_str());
    tracker::Prompt p;
    if (swscanf_s(get(L"--box").c_str(), L"%f,%f,%f,%f", &p.x0, &p.y0, &p.x1, &p.y1) != 4 || w < 8 || h < 8 || n < 1) {
        printf("FAIL: usage: see the comment at the top of tests/track_test.cpp\n");
        return 1;
    }
    EffectManifest fx;
    std::string err;
    if (!loadManifest(get(L"--effect"), fx, err)) { printf("FAIL: manifest: %s\n", err.c_str()); return 1; }
    if (!fx.isTracker()) { printf("FAIL: %s is not a tracker effect\n", fx.id.c_str()); return 1; }
    engine::setRuntimeFiles(L"..\\bundle\\OnnxFX.ofx.bundle\\Contents\\Win64\\onnxfx_ort.dll",
                            L"..\\bundle\\OnnxFX.ofx.bundle\\Contents\\Win64\\onnxfx_dml.dll");
    engine::setEffects({fx});

    std::vector<float> frames((size_t)w * h * 4 * n);
    std::ifstream f(get(L"--frames"), std::ios::binary);
    if (!f.read((char*)frames.data(), frames.size() * sizeof(float))) { printf("FAIL: cannot read the frames\n"); return 1; }
    auto rowsOf = [&](int i) { return engine::RowFn([&frames, i, w, h](int y) { return &frames[(((size_t)i * h) + y) * w * 4]; }); };
    int fetched = 0;
    auto fetch = [&](int i, const tracker::UseFn& use) {
        if (i < 0 || i >= n) return false;
        ++fetched;
        use(rowsOf(i), w, h);
        return true;
    };

    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    const std::wstring how = get(L"--order", L"forward");
    if (how == L"shuffle") std::shuffle(order.begin(), order.end(), std::mt19937(7));
    else if (how == L"backward") std::reverse(order.begin(), order.end());
    const uint64_t instance = _wtoi(get(L"--instance", L"1").c_str());

    std::vector<std::vector<float>> mattes(n);
    const auto t0 = std::chrono::steady_clock::now();
    int tracked = 0;
    for (int i : order) {
        tracker::Info info;
        if (!tracker::matte(0, instance, key, p, false, i, rowsOf(i), w, h, fetch, nullptr, mattes[i], info)) {
            printf("FAIL: no matte for frame %d (see the log)\n", i);
            return 1;
        }
        tracked += info.tracked;
        int from = 0, to = 0;
        if (tracker::pending(0, instance, key, p, false, i, from, to)) {
            printf("FAIL: frame %d still pending (%d..%d) after its matte was made\n", i, from, to);
            return 1;
        }
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    double area = 0;
    for (const auto& m : mattes)
        for (float v : m) area += v > 0.5f;
    printf("TRACK %s: %d frames, key frame %d, order %ls: %d frames tracked, %d fetched, %.0f ms per frame, mean area %.1f%%\n",
           fx.id.c_str(), n, key, how.c_str(), tracked, fetched, ms / n, 100.0 * area / ((double)n * tracker::kMaskRes * tracker::kMaskRes));
    if (a.count(L"--out")) {
        std::ofstream o(get(L"--out"), std::ios::binary);
        for (const auto& m : mattes) o.write((const char*)m.data(), m.size() * sizeof(float));
    }
    return 0;
}
