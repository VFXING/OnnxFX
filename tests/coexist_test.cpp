// Out-of-host isolation test.
// 1. Load the HOST's onnxruntime.dll first (e.g. Resolve's 1.13), like Resolve would have it in-process.
// 2. Load our private renamed ORT (onnxfx_ort.dll) and run invert.onnx on a small image.
// 3. Verify: two distinct modules, two versions, correct output.
// Usage: coexist_test <host onnxruntime.dll|none> <onnxfx_ort.dll> <invert.onnx>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "ort_loader.h"
#include "log.h"

using namespace onnxfx;

int wmain(int argc, wchar_t** argv) {
    if (argc != 4) {
        fwprintf(stderr, L"usage: coexist_test <host onnxruntime.dll|none> <onnxfx_ort.dll> <model.onnx>\n");
        return 2;
    }
    int failures = 0;
    HMODULE hostOrt = nullptr;
    if (std::wstring(argv[1]) != L"none") {
        hostOrt = LoadLibraryExW(argv[1], nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
        if (!hostOrt) {
            printf("FAIL: could not preload host ORT (GetLastError=%lu)\n", GetLastError());
            return 1;
        }
        using GetApiBaseFn = const OrtApiBase*(ORT_API_CALL*)();
        auto base = reinterpret_cast<GetApiBaseFn>(GetProcAddress(hostOrt, "OrtGetApiBase"));
        printf("host ORT preloaded: version %s\n", base ? base()->GetVersionString() : "?");
    }
    printf("%s\n", describeHostOrt().c_str());
    printf("%s\n", describeModule(L"msvcp140.dll").c_str());

    OrtRuntime rt;
    std::string err;
    if (!loadOrt(argv[2], rt, err)) {
        printf("FAIL: %s\n", err.c_str());
        return 1;
    }
    printf("private ORT: version %s from %s\n", rt.version.c_str(), narrow(rt.loadedPath).c_str());
    if (hostOrt && rt.module == hostOrt) {
        printf("FAIL: private ORT resolved to the host module\n");
        ++failures;
    }

    OnnxModel model;
    if (!model.open(rt, argv[3], err)) {
        printf("FAIL: model open: %s\n", err.c_str());
        return 1;
    }
    const int c = 3, h = 4, w = 5;
    std::vector<float> in(c * h * w), out;
    for (size_t i = 0; i < in.size(); ++i) in[i] = float(i) / float(in.size());
    if (!model.run(in, c, h, w, out, err)) {
        printf("FAIL: run: %s\n", err.c_str());
        return 1;
    }
    for (size_t i = 0; i < in.size(); ++i)
        if (std::fabs(out[i] - (1.0f - in[i])) > 1e-6f) {
            printf("FAIL: out[%zu]=%f expected %f\n", i, out[i], 1.0f - in[i]);
            ++failures;
            break;
        }
    // A second, larger run to exercise the thread pool.
    std::vector<float> big(3 * 1080 * 1920, 0.25f);
    if (!model.run(big, 3, 1080, 1920, out, err) || std::fabs(out[12345] - 0.75f) > 1e-6f) {
        printf("FAIL: 1080p run: %s\n", err.c_str());
        ++failures;
    }
    printf(failures ? "RESULT: FAIL (%d)\n" : "RESULT: PASS\n", failures);
    return failures ? 1 : 0;
}
