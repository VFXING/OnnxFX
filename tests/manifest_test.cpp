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
    { std::ofstream(dir + L"\\m2.onnx") << "x"; }
    { std::ofstream(dir + L"\\config.json") << R"({"id2label":{"1":"person","0":"background","2":"car"}})"; }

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
        {"divide 0", R"({"id":"a","label":"x","model":"m.onnx","input":{"resize":{"divide":0}},"output":{}})", "\"divide\" must be a whole number"},
        {"std of zero", R"({"id":"a","label":"x","model":"m.onnx","input":{"resize":{"native":true},"std":[1,0,1]},"output":{}})", "must not be 0"},
        {"2 output channels", R"({"id":"a","label":"x","model":"m.onnx","input":{"resize":{"native":true}},"output":{"channels":2}})", "1 or 3"},
        {"bad input range", R"({"id":"a","label":"x","model":"m.onnx","input":{"resize":{"native":true},"range":100},"output":{}})", "must be 1 (pixels 0..1) or 255"},
        {"bad channel order", R"({"id":"a","label":"x","model":"m.onnx","input":{"resize":{"native":true},"channel_order":"gbr"},"output":{}})", "must be rgb or bgr"},
        {"bad output scale", R"({"id":"a","label":"x","model":"m.onnx","input":{"resize":{"native":true}},"output":{"scale":"big"}})", "\"scale\" must be a number"},
        {"bad output index", R"({"id":"a","label":"x","model":"m.onnx","input":{"resize":{"native":true}},"output":{"index":-1}})", "\"index\" must be a whole number"},
        {"unknown normalize", R"({"id":"a","label":"x","model":"m.onnx","input":{"resize":{"native":true}},"output":{"normalize":"log"}})", "minmax, clamp, sigmoid or none"},
        {"classes listed", R"({"id":"a","label":"x","model":"m.onnx","input":{"resize":{"native":true}},"output":{"classes":["sky","person"],"class":"person"}})", nullptr},
        {"classes from config.json", R"({"id":"a","label":"x","model":"m.onnx","input":{"resize":{"native":true}},"output":{"classes":"config.json"}})", nullptr},
        {"classes config missing", R"({"id":"a","label":"x","model":"m.onnx","input":{"resize":{"native":true}},"output":{"classes":"nope.json"}})", "cannot open nope.json"},
        {"classes config outside folder", R"({"id":"a","label":"x","model":"m.onnx","input":{"resize":{"native":true}},"output":{"classes":"..\\c.json"}})", "inside the effect folder"},
        {"unknown default class", R"({"id":"a","label":"x","model":"m.onnx","input":{"resize":{"native":true}},"output":{"classes":["sky","person"],"class":"cat"}})", "not one of the classes"},
        {"one class only", R"({"id":"a","label":"x","model":"m.onnx","input":{"resize":{"native":true}},"output":{"classes":["sky"]}})", "2 to 1000 classes"},
        {"classes plus channels", R"({"id":"a","label":"x","model":"m.onnx","input":{"resize":{"native":true}},"output":{"classes":["a","b"],"channels":1}})", "cannot be combined"},
        {"nhwc layout", R"({"id":"a","label":"x","model":"m.onnx","input":{"resize":{"native":true},"layout":"nhwc"},"output":{"layout":"nhwc"}})", nullptr},
        {"unknown layout", R"({"id":"a","label":"x","model":"m.onnx","input":{"resize":{"native":true},"layout":"chw"},"output":{}})", "must be nchw or nhwc"},
        {"class without classes", R"({"id":"a","label":"x","model":"m.onnx","input":{"resize":{"native":true}},"output":{"class":"a"}})", "needs \"output.classes\""},
        {"adobe slot", R"({"id":"a","label":"x","adobe_slot":2,"model":"m.onnx","input":{"resize":{"native":true}},"output":{}})", nullptr},
        {"adobe slot out of range", R"({"id":"a","label":"x","adobe_slot":5,"model":"m.onnx","input":{"resize":{"native":true}},"output":{}})", "\"adobe_slot\""},
        {"mask input", R"({"id":"a","label":"x","model":"m.onnx","input":{"resize":{"native":true},"mask":"mask"},"output":{"channels":3}})", nullptr},
        {"mask with grey output", R"({"id":"a","label":"x","model":"m.onnx","input":{"resize":{"native":true},"mask":"mask"},"output":{"channels":1}})", "needs \"channels\": 3"},
        {"grey input", R"({"id":"a","label":"x","model":"m.onnx","input":{"resize":{"native":true},"channels":1,"mean":[0.5],"std":[0.5]},"output":{}})", nullptr},
        {"two input channels", R"({"id":"a","label":"x","model":"m.onnx","input":{"resize":{"native":true},"channels":2},"output":{}})", "3 (colour) or 1 (grey)"},
        {"mean of 2", R"({"id":"a","label":"x","model":"m.onnx","input":{"resize":{"native":true},"mean":[1,2]},"output":{}})", "array of 3 numbers"},
        {"variants", R"({"id":"a","label":"x","variants":{"label":"Look","default":"B","models":[{"name":"A","model":"m.onnx"},{"name":"B","model":{"gpu":"m2.onnx","cpu":"m.onnx"}}]},"input":{"resize":{"native":true}},"output":{}})", nullptr},
        {"variants plus model", R"({"id":"a","label":"x","model":"m.onnx","variants":{"label":"Look","default":"B","models":[{"name":"A","model":"m.onnx"},{"name":"B","model":{"gpu":"m2.onnx","cpu":"m.onnx"}}]},"input":{"resize":{"native":true}},"output":{}})", "not both"},
        {"one variant", R"({"id":"a","label":"x","variants":{"models":[{"name":"A","model":"m.onnx"}]},"input":{"resize":{"native":true}},"output":{}})", "2 to 100"},
        {"variant without name", R"({"id":"a","label":"x","variants":{"models":[{"model":"m.onnx"},{"name":"B","model":"m.onnx"}]},"input":{"resize":{"native":true}},"output":{}})", "name"},
        {"variant file missing", R"({"id":"a","label":"x","variants":{"models":[{"name":"A","model":"m.onnx"},{"name":"B","model":"gone.onnx"}]},"input":{"resize":{"native":true}},"output":{}})", "model file not found"},
        {"unknown default variant", R"({"id":"a","label":"x","variants":{"default":"C","models":[{"name":"A","model":"m.onnx"},{"name":"B","model":"m.onnx"}]},"input":{"resize":{"native":true}},"output":{}})", "not one of the variants"},
        {"variants plus classes", R"({"id":"a","label":"x","variants":{"models":[{"name":"A","model":"m.onnx"},{"name":"B","model":"m.onnx"}]},"input":{"resize":{"native":true}},"output":{"classes":["a","b"]}})", "cannot be combined with \"variants\""},
    };
    for (const Case& c : cases) {
        { std::ofstream(dir + L"\\manifest.json", std::ios::binary | std::ios::trunc) << c.json; }
        EffectManifest m;
        std::string err;
        const bool ok = loadManifest(dir, m, err);
        if (!c.errorContains) expect(ok, std::string(c.name) + (ok ? "" : " -> " + err));
        else expect(!ok && err.find(c.errorContains) != std::string::npos, std::string(c.name) + " -> " + err);
    }

    {  // id2label order comes from the numbers, not the file order
        EffectManifest m;
        std::string err;
        { std::ofstream(dir + L"\\manifest.json", std::ios::binary | std::ios::trunc) << R"({"id":"a","label":"x","model":"m.onnx","input":{"resize":{"native":true}},"output":{"classes":"config.json","class":"car"}})"; }
        const bool ok = loadManifest(dir, m, err);
        expect(ok && m.classes.size() == 3 && m.classes[0] == "background" && m.classes[2] == "car" && m.defaultClass == 2 && m.outChannels == 3,
               "config.json id2label read in index order, default class by name");
    }

    {  // variants: popup names, default by name, per-variant GPU/CPU files
        EffectManifest m;
        std::string err;
        { std::ofstream(dir + L"\\manifest.json", std::ios::binary | std::ios::trunc) << R"({"id":"a","label":"x","variants":{"label":"Look","default":"B","models":[{"name":"A","model":"m.onnx"},{"name":"B","model":{"gpu":"m2.onnx","cpu":"m.onnx"}}]},"input":{"resize":{"native":true}},"output":{"channels":3}})"; }
        const bool ok = loadManifest(dir, m, err);
        expect(ok && m.variants.size() == 2 && m.hasChoice() && m.choiceLabel() == "Look" && m.choiceNames()[1] == "B" && m.defaultClass == 1 &&
                   m.modelPath(true, 1).ends_with(L"m2.onnx") && m.modelPath(false, 1).ends_with(L"\\m.onnx") && m.modelPath(true, 7).ends_with(L"m2.onnx") &&
                   m.modelGpu.ends_with(L"\\m.onnx"),
               "variants: label, names, default, per-variant files, out-of-range clamps" + (ok ? "" : " -> " + err));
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
    s.resize = EffectManifest::Resize::Divide, s.divide = 4, s.multipleOf = 1;
    modelInputSize(s, 1920, 1080, mw, mh);
    expect(mw == 480 && mh == 270, "1920x1080, divide 4 -> " + std::to_string(mw) + "x" + std::to_string(mh));
    s.variants = {{"2x", L"a.onnx", L"a.onnx", 2}, {"4x", L"a.onnx", L"a.onnx", 0}};
    modelInputSize(s, 1920, 1080, mw, mh, 0);
    expect(mw == 960 && mh == 540, "variant with divide 2 overrides -> " + std::to_string(mw) + "x" + std::to_string(mh));
    modelInputSize(s, 1920, 1080, mw, mh, 1);
    expect(mw == 480 && mh == 270, "variant without divide keeps the manifest's -> " + std::to_string(mw) + "x" + std::to_string(mh));

    printf("%s: %d failure(s)\n", failures ? "RESULT: FAIL" : "RESULT: PASS", failures);
    return failures ? 1 : 0;
}
