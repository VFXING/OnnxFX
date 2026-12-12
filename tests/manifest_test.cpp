// Checks manifest parsing: the shipped effects must load, and broken manifests must be rejected
// with a clear reason instead of crashing. Usage: manifest_test <effects folder>
#include <windows.h>

#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "log.h"
#include "manifest.h"

using namespace onnxfx;

static int failures = 0;
static void expect(bool ok, const std::string& what) {
    printf("%s  %s\n", ok ? "pass" : "FAIL", what.c_str());
    if (!ok) ++failures;
}

int wmain(int argc, wchar_t** argv) {
    if (argc < 2) { printf("usage: manifest_test <effects folder>\n"); return 2; }

    // 1. Shipped effects
    DiscoveredEffects found = discoverEffects({argv[1]});
    for (const auto& p : found.problems) printf("problem: %s\n", p.c_str());
    expect(found.problems.empty(), "shipped manifests have no problems");
    for (const auto& fx : found.effects) printf("  loaded %s: %s\n", fx.id.c_str(), fx.label.c_str());
    expect(found.effects.size() >= 3, "at least 3 shipped effects found");

    // 2. Broken manifests in a temporary folder
    wchar_t tmp[MAX_PATH];
    GetTempPathW(MAX_PATH, tmp);
    const std::wstring root = std::wstring(tmp) + L"onnxfx_manifest_test";
    CreateDirectoryW(root.c_str(), nullptr);
    const std::wstring dir = root + L"\\case";
    CreateDirectoryW(dir.c_str(), nullptr);
    { std::ofstream(dir + L"\\m.onnx") << "x"; }

    const std::string valid =
        R"({"id":"ok","label":"OK","model":"m.onnx","input":{"resize":{"short_side":512,"multiple_of":32}},"output":{"channels":1}})";
    struct Case { const char* name; std::string json; const char* errorContains; };
    std::vector<Case> cases = {
        {"valid manifest", valid, nullptr},
        {"not JSON", "{ id: ok", "JSON line 1"},
        {"missing id", R"({"label":"x","model":"m.onnx","input":{"resize":{"native":true}},"output":{}})", "missing \"id\""},
        {"bad id", R"({"id":"Bad Id","label":"x","model":"m.onnx","input":{"resize":{"native":true}},"output":{}})", "\"id\" must be"},
        {"model outside folder", R"({"id":"a","label":"x","model":"..\\evil.onnx","input":{"resize":{"native":true}},"output":{}})", "inside the effect folder"},
        {"model file missing", R"({"id":"a","label":"x","model":"none.onnx","input":{"resize":{"native":true}},"output":{}})", "not found"},
        {"no resize rule", R"({"id":"a","label":"x","model":"m.onnx","input":{"resize":{}},"output":{}})", "needs short_side"},
        {"std of zero", R"({"id":"a","label":"x","model":"m.onnx","input":{"resize":{"native":true},"std":[1,0,1]},"output":{}})", "must not be 0"},
        {"2 output channels", R"({"id":"a","label":"x","model":"m.onnx","input":{"resize":{"native":true}},"output":{"channels":2}})", "1 or 3"},
        {"unknown normalize", R"({"id":"a","label":"x","model":"m.onnx","input":{"resize":{"native":true}},"output":{"normalize":"log"}})", "minmax, clamp or none"},
    };
    for (const Case& c : cases) {
        { std::ofstream(dir + L"\\manifest.json", std::ios::binary | std::ios::trunc) << c.json; }
        EffectManifest m;
        std::string err;
        const bool ok = loadManifest(dir, m, err);
        if (!c.errorContains) expect(ok, std::string(c.name) + (ok ? "" : " -> " + err));
        else expect(!ok && err.find(c.errorContains) != std::string::npos, std::string(c.name) + " -> " + err);
    }

    // 3. Duplicate ids: the first root wins, the second is reported
    DiscoveredEffects dup = discoverEffects({argv[1], argv[1]});
    expect(dup.effects.size() == found.effects.size() && dup.problems.size() == found.effects.size(), "duplicate ids are skipped and reported");

    // 4. Input sizes
    EffectManifest s;
    s.resize = EffectManifest::Resize::ShortSide, s.shortSide = 518, s.multipleOf = 14;
    int mw, mh;
    modelInputSize(s, 1920, 1080, mw, mh);
    expect(mw == 924 && mh == 518, "1920x1080, short side 518, multiple of 14 -> " + std::to_string(mw) + "x" + std::to_string(mh));
    s.shortSide = 512, s.multipleOf = 32;
    modelInputSize(s, 1080, 1920, mw, mh);
    expect(mw == 512 && mh == 896, "1080x1920 portrait, short side 512, multiple of 32 -> " + std::to_string(mw) + "x" + std::to_string(mh));

    printf("%s: %d failure(s)\n", failures ? "RESULT: FAIL" : "RESULT: PASS", failures);
    return failures ? 1 : 0;
}
