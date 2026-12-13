#include "manifest.h"

#include <windows.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <set>
#include <sstream>

#include "json.h"
#include "log.h"

namespace onnxfx {

namespace {

std::wstring widen(const std::string& s) {
    if (s.empty()) return {};
    int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), nullptr, 0);
    std::wstring w(n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), w.data(), n);
    return w;
}

bool fileExists(const std::wstring& p) {
    DWORD a = GetFileAttributesW(p.c_str());
    return a != INVALID_FILE_ATTRIBUTES && !(a & FILE_ATTRIBUTE_DIRECTORY);
}

// Small helpers that fill err with the field name when something is missing or wrong.
const json::Value* need(const json::Value& obj, const char* key, std::string& err) {
    const json::Value* v = obj.find(key);
    if (!v) err = std::string("missing \"") + key + "\"";
    return v;
}
bool getString(const json::Value& obj, const char* key, std::string& out, std::string& err, bool required) {
    const json::Value* v = obj.find(key);
    if (!v) {
        if (required) err = std::string("missing \"") + key + "\"";
        return !required;
    }
    if (!v->isString()) { err = std::string("\"") + key + "\" must be a string"; return false; }
    out = v->s;
    return true;
}
bool getInt(const json::Value& obj, const char* key, int& out, int lo, int hi, std::string& err) {
    const json::Value* v = obj.find(key);
    if (!v) return true;
    if (!v->isNumber() || v->n != std::floor(v->n) || v->n < lo || v->n > hi) {
        err = std::string("\"") + key + "\" must be a whole number from " + std::to_string(lo) + " to " + std::to_string(hi);
        return false;
    }
    out = (int)v->n;
    return true;
}
bool getFloat(const json::Value& obj, const char* key, float& out, std::string& err) {
    const json::Value* v = obj.find(key);
    if (!v) return true;
    if (!v->isNumber() || !std::isfinite(v->n)) {
        err = std::string("\"") + key + "\" must be a number";
        return false;
    }
    out = (float)v->n;
    return true;
}
bool getChannelOrder(const json::Value& obj, const char* section, bool& bgr, std::string& err) {
    std::string order = "rgb";
    if (!getString(obj, "channel_order", order, err, false)) return false;
    if (order == "rgb") bgr = false;
    else if (order == "bgr") bgr = true;
    else { err = std::string("\"") + section + ".channel_order\" must be rgb or bgr"; return false; }
    return true;
}
bool getVec3(const json::Value& obj, const char* key, std::array<float, 3>& out, std::string& err) {
    const json::Value* v = obj.find(key);
    if (!v) return true;
    if (!v->isArray() || (v->a.size() != 3 && v->a.size() != 1) || !std::all_of(v->a.begin(), v->a.end(), [](auto& e) { return e.isNumber(); })) {
        err = std::string("\"") + key + "\" must be an array of 3 numbers (or 1, used for every channel)";
        return false;
    }
    for (int i = 0; i < 3; ++i) out[i] = (float)v->a[v->a.size() == 1 ? 0 : i].n;
    return true;
}

bool readText(const std::wstring& path, std::string& text) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::stringstream ss;
    ss << f.rdbuf();
    text = ss.str();
    if (text.size() >= 3 && (unsigned char)text[0] == 0xEF && (unsigned char)text[1] == 0xBB && (unsigned char)text[2] == 0xBF)
        text.erase(0, 3);  // UTF-8 byte order mark
    return true;
}

bool safeFileName(const std::string& f) {
    return f.find("..") == std::string::npos && f.find(':') == std::string::npos && (f.empty() || (f.front() != '/' && f.front() != '\\'));
}

constexpr size_t kMaxClasses = 1000;

bool parseLayout(const json::Value& obj, const char* section, bool& nhwc, std::string& err) {
    std::string layout = "nchw";
    if (!getString(obj, "layout", layout, err, false)) return false;
    if (layout != "nchw" && layout != "nhwc") { err = std::string("\"") + section + ".layout\" must be nchw or nhwc"; return false; }
    nhwc = layout == "nhwc";
    return true;
}

// "classes": ["a", "b", ...] or "classes": "config.json" (a Hugging Face config with "id2label").
bool parseClasses(const json::Value& v, EffectManifest& m, std::string& err) {
    std::vector<std::string> names;
    if (v.isArray()) {
        for (const json::Value& e : v.a) {
            if (!e.isString() || e.s.empty() || e.s.size() > 64) { err = "\"output.classes\" entries must be names of 1-64 characters"; return false; }
            names.push_back(e.s);
        }
    } else if (v.isString()) {
        if (!safeFileName(v.s)) { err = "\"output.classes\" file must be inside the effect folder"; return false; }
        std::string text;
        if (!readText(m.folder + L"\\" + widen(v.s), text)) { err = "cannot open " + v.s + " named by \"output.classes\""; return false; }
        json::Value cfg;
        try { cfg = json::parse(text); } catch (const std::exception& e) { err = v.s + ": " + e.what(); return false; }
        const json::Value* map = cfg.find("id2label");
        if (!map || !map->isObject()) { err = v.s + " has no \"id2label\" object"; return false; }
        names.resize(map->o.size());
        for (const auto& [key, label] : map->o) {
            char* end = nullptr;
            const long i = std::strtol(key.c_str(), &end, 10);
            if (key.empty() || *end || i < 0 || (size_t)i >= names.size() || !label.isString() || !names[i].empty()) {
                err = v.s + ": \"id2label\" must map 0..N-1 to names";
                return false;
            }
            names[i] = label.s.empty() ? "class " + key : label.s.substr(0, 64);
        }
    } else {
        err = "\"output.classes\" must be a list of names or the name of a config.json with \"id2label\"";
        return false;
    }
    if (names.size() < 2 || names.size() > kMaxClasses) {
        err = "\"output.classes\" needs 2 to " + std::to_string(kMaxClasses) + " classes";
        return false;
    }
    m.classes = std::move(names);
    return true;
}

bool parseManifest(const json::Value& root, EffectManifest& m, std::string& err) {
    if (!root.isObject()) { err = "the file must contain a JSON object"; return false; }
    if (!getString(root, "id", m.id, err, true)) return false;
    if (m.id.empty() || m.id.size() > 48 ||
        !std::all_of(m.id.begin(), m.id.end(), [](char c) { return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == '-'; })) {
        err = "\"id\" must be 1-48 characters of a-z, 0-9, _ or -";
        return false;
    }
    if (!getString(root, "label", m.label, err, true) || !getString(root, "group", m.group, err, false) ||
        !getString(root, "description", m.description, err, false) || !getString(root, "license", m.license, err, false) ||
        !getString(root, "source", m.source, err, false))
        return false;
    if (!getInt(root, "adobe_slot", m.adobeSlot, 1, 4, err)) return false;

    // model, or variants (several models behind one popup)
    auto parseModel = [&](const json::Value& model, std::wstring& gpuPath, std::wstring& cpuPath) {
        std::string gpu, cpu;
        if (model.isString()) gpu = model.s;
        else if (model.isObject()) {
            if (!getString(model, "gpu", gpu, err, true) || !getString(model, "cpu", cpu, err, false)) return false;
        } else { err = "\"model\" must be a file name or {\"gpu\": ..., \"cpu\": ...}"; return false; }
        for (const std::string* f : {&gpu, &cpu}) {
            if (!safeFileName(*f)) {
                err = "model file names must be inside the effect folder: \"" + *f + "\"";
                return false;
            }
        }
        gpuPath = m.folder + L"\\" + widen(gpu);
        cpuPath = cpu.empty() ? gpuPath : m.folder + L"\\" + widen(cpu);
        for (const std::wstring* p : {&gpuPath, &cpuPath})
            if (!fileExists(*p)) { err = "model file not found: " + narrow(*p); return false; }
        return true;
    };
    const json::Value* variants = root.find("variants");
    if (variants) {
        if (root.find("model")) { err = "use \"model\" or \"variants\", not both"; return false; }
        const json::Value* list = variants->isObject() ? variants->find("models") : nullptr;
        if (!list || !list->isArray() || list->a.size() < 2 || list->a.size() > 100) {
            err = "\"variants\" must be {\"label\": ..., \"models\": [2 to 100 of {\"name\": ..., \"model\": ...}]}";
            return false;
        }
        if (!getString(*variants, "label", m.variantLabel, err, false)) return false;
        m.variantLabel = m.variantLabel.substr(0, 32);
        for (const json::Value& item : list->a) {
            EffectManifest::Variant v;
            const json::Value* model = item.isObject() ? item.find("model") : nullptr;
            if (!model || !getString(item, "name", v.name, err, true)) {
                if (err.empty()) err = "each variant needs \"name\" and \"model\"";
                return false;
            }
            v.name = v.name.substr(0, 64);
            if (!parseModel(*model, v.modelGpu, v.modelCpu)) return false;
            if (!getInt(item, "divide", v.divide, 1, 16, err)) return false;
            m.variants.push_back(std::move(v));
        }
        m.modelGpu = m.variants[0].modelGpu, m.modelCpu = m.variants[0].modelCpu;
        std::string pick;
        if (!getString(*variants, "default", pick, err, false)) return false;
        if (!pick.empty()) {
            auto it = std::find_if(m.variants.begin(), m.variants.end(), [&](auto& v) { return v.name == pick; });
            if (it == m.variants.end()) { err = "\"variants.default\" \"" + pick + "\" is not one of the variants"; return false; }
            m.defaultClass = (int)(it - m.variants.begin());
        }
    } else {
        const json::Value* model = need(root, "model", err);
        if (!model || !parseModel(*model, m.modelGpu, m.modelCpu)) return false;
    }
    if (const json::Value* pipe = root.find("pipeline")) {
        const json::Value* files = pipe->isObject() ? pipe->find("files") : nullptr;
        if (!getString(*pipe, "kind", m.pipeline, err, true)) return false;
        if (m.pipeline != "sam2_video") { err = "\"pipeline.kind\" must be sam2_video"; return false; }
        if (!files || !files->isObject()) { err = "\"pipeline.files\" must be an object of file names"; return false; }
        for (const char* key : {"mask_decoder", "memory_encoder", "memory_attention", "pointer_tpos", "constants"}) {
            std::string f;
            if (!getString(*files, key, f, err, true)) return false;
            if (!safeFileName(f)) { err = "pipeline file names must be inside the effect folder: \"" + f + "\""; return false; }
            const std::wstring p = m.folder + L"\\" + widen(f);
            if (!fileExists(p)) { err = "pipeline file not found: " + narrow(p); return false; }
            m.pipelineFiles.push_back({key, p});
        }
        if (!m.variants.empty()) { err = "a pipeline effect has one \"model\", not variants"; return false; }
    }

    // input
    const json::Value* input = need(root, "input", err);
    if (!input) return false;
    if (!input->isObject()) { err = "\"input\" must be an object"; return false; }
    const json::Value* resize = need(*input, "resize", err);
    if (!resize) return false;
    if (!resize->isObject()) { err = "\"input.resize\" must be an object"; return false; }
    if (resize->find("short_side")) {
        m.resize = EffectManifest::Resize::ShortSide;
        if (!getInt(*resize, "short_side", m.shortSide, 32, 4096, err)) return false;
    } else if (resize->find("width") || resize->find("height")) {
        m.resize = EffectManifest::Resize::Fixed;
        if (!resize->find("width") || !resize->find("height")) { err = "\"input.resize\" needs both width and height"; return false; }
        if (!getInt(*resize, "width", m.fixedW, 8, 8192, err) || !getInt(*resize, "height", m.fixedH, 8, 8192, err)) return false;
    } else if (const json::Value* nat = resize->find("native"); nat && nat->isBool() && nat->b) {
        m.resize = EffectManifest::Resize::Native;
    } else if (resize->find("divide")) {
        m.resize = EffectManifest::Resize::Divide;
        if (!getInt(*resize, "divide", m.divide, 1, 16, err)) return false;
    } else {
        err = "\"input.resize\" needs short_side, width + height, \"native\": true or divide";
        return false;
    }
    if (!getInt(*resize, "multiple_of", m.multipleOf, 1, 256, err)) return false;
    if (!getVec3(*input, "mean", m.mean, err) || !getVec3(*input, "std", m.stdev, err)) return false;
    if (std::any_of(m.stdev.begin(), m.stdev.end(), [](float s) { return s == 0.0f; })) { err = "\"input.std\" values must not be 0"; return false; }
    if (!parseLayout(*input, "input", m.inputNHWC, err)) return false;
    if (!getChannelOrder(*input, "input", m.inputBGR, err)) return false;
    if (!getInt(*input, "channels", m.inputChannels, 1, 3, err)) return false;
    if (!getString(*input, "mask", m.maskInput, err, false)) return false;
    if (m.inputChannels == 2) { err = "\"input.channels\" must be 3 (colour) or 1 (grey)"; return false; }
    if (!getFloat(*input, "range", m.inputRange, err)) return false;
    if (m.inputRange != 1 && m.inputRange != 255) { err = "\"input.range\" must be 1 (pixels 0..1) or 255 (pixels 0..255)"; return false; }
    if (const json::Value* dims = input->find("dims")) {
        if (dims->type == json::Value::Type::Null) m.pinDims = false;
        else if (!dims->isObject() || !getString(*dims, "batch", m.dimBatch, err, false) ||
                 !getString(*dims, "height", m.dimHeight, err, false) || !getString(*dims, "width", m.dimWidth, err, false)) {
            if (err.empty()) err = "\"input.dims\" must be an object or null";
            return false;
        }
    }

    // output
    const json::Value* output = need(root, "output", err);
    if (!output) return false;
    if (!output->isObject()) { err = "\"output\" must be an object"; return false; }
    if (!parseLayout(*output, "output", m.outputNHWC, err)) return false;
    if (!getString(*output, "name", m.outputName, err, false) || !getInt(*output, "index", m.outputIndex, 0, 255, err)) return false;
    if (!getFloat(*output, "scale", m.outScale, err) || !getFloat(*output, "offset", m.outOffset, err)) return false;
    if (!getChannelOrder(*output, "output", m.outputBGR, err)) return false;
    if (const json::Value* classes = output->find("classes")) {
        if (variants) { err = "\"output.classes\" cannot be combined with \"variants\""; return false; }
        if (!parseClasses(*classes, m, err)) return false;
        m.outChannels = (int)m.classes.size();
        if (output->find("channels") || output->find("normalize")) {
            err = "\"output.classes\" cannot be combined with \"channels\" or \"normalize\" (the class count sets the channels)";
            return false;
        }
        std::string pick;
        if (!getString(*output, "class", pick, err, false)) return false;
        if (!pick.empty()) {
            auto it = std::find(m.classes.begin(), m.classes.end(), pick);
            if (it == m.classes.end()) { err = "\"output.class\" \"" + pick + "\" is not one of the classes"; return false; }
            m.defaultClass = (int)(it - m.classes.begin());
        }
    } else {
        if (output->find("class")) { err = "\"output.class\" needs \"output.classes\""; return false; }
        if (!getInt(*output, "channels", m.outChannels, 1, 3, err)) return false;
        if (m.outChannels == 2) { err = "\"output.channels\" must be 1 or 3"; return false; }
    }
    std::string norm = "none", view = "grey";
    if (!getString(*output, "normalize", norm, err, false) || !getString(*output, "view", view, err, false)) return false;
    if (norm == "minmax") m.normalize = EffectManifest::Normalize::MinMax;
    else if (norm == "clamp") m.normalize = EffectManifest::Normalize::Clamp;
    else if (norm == "sigmoid") m.normalize = EffectManifest::Normalize::Sigmoid;
    else if (norm == "none") m.normalize = EffectManifest::Normalize::None;
    else { err = "\"output.normalize\" must be minmax, clamp, sigmoid or none"; return false; }
    if (view == "grey") m.defaultView = EffectManifest::View::Grey;
    else if (view == "alpha") m.defaultView = EffectManifest::View::Alpha;
    else { err = "\"output.view\" must be grey or alpha"; return false; }
    if (!m.maskInput.empty() && (m.outChannels != 3 || m.isClasses())) {
        err = "an effect with \"input.mask\" fills the transparent pixels: its output needs \"channels\": 3";
        return false;
    }
    return true;
}

}  // namespace

bool loadManifest(const std::wstring& folder, EffectManifest& out, std::string& err) {
    std::string text;
    if (!readText(folder + L"\\manifest.json", text)) { err = "cannot open manifest.json"; return false; }
    EffectManifest m;
    m.folder = folder;
    try {
        if (!parseManifest(json::parse(text), m, err)) return false;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    out = std::move(m);
    return true;
}

DiscoveredEffects discoverEffects(const std::vector<std::wstring>& roots) {
    DiscoveredEffects result;
    std::set<std::string> seen;
    auto subfolders = [](const std::wstring& dir) {
        std::vector<std::wstring> folders;
        WIN32_FIND_DATAW fd;
        HANDLE h = FindFirstFileW((dir + L"\\*").c_str(), &fd);
        if (h == INVALID_HANDLE_VALUE) return folders;
        do {
            if ((fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) && wcscmp(fd.cFileName, L".") && wcscmp(fd.cFileName, L".."))
                folders.push_back(dir + L"\\" + fd.cFileName);
        } while (FindNextFileW(h, &fd));
        FindClose(h);
        std::sort(folders.begin(), folders.end());  // stable order across runs
        return folders;
    };
    for (const std::wstring& root : roots) {
        std::vector<std::wstring> folders;
        for (const std::wstring& folder : subfolders(root)) {
            if (fileExists(folder + L"\\manifest.json")) {
                folders.push_back(folder);
                continue;
            }
            // One wrapper folder is allowed: Windows' "Extract All" puts a zip's contents in a folder
            // named after the zip (effects\OnnxFX-x-remove-addon\remove).
            for (const std::wstring& inner : subfolders(folder))
                if (fileExists(inner + L"\\manifest.json")) folders.push_back(inner);
        }
        for (const std::wstring& folder : folders) {
            EffectManifest m;
            std::string err;
            if (!loadManifest(folder, m, err)) {
                result.problems.push_back(narrow(folder) + ": " + err);
                continue;
            }
            if (!seen.insert(m.id).second) {
                result.problems.push_back(narrow(folder) + ": id \"" + m.id + "\" is already used by another effect; skipped");
                continue;
            }
            result.effects.push_back(std::move(m));
        }
    }
    return result;
}

void modelInputSize(const EffectManifest& fx, int w, int h, int& mw, int& mh, int variant) {
    EffectManifest::Resize resize = fx.resize;
    int divide = fx.divide;
    if (variant >= 0 && variant < (int)fx.variants.size() && fx.variants[variant].divide > 0)
        resize = EffectManifest::Resize::Divide, divide = fx.variants[variant].divide;
    const EffectManifest& m = fx;
    const int k = m.multipleOf;
    auto round = [k](double v) { return std::max(k, (int)std::lround(v / k) * k); };
    switch (resize) {
        case EffectManifest::Resize::Fixed: mw = m.fixedW, mh = m.fixedH; break;
        case EffectManifest::Resize::Native: mw = round(w), mh = round(h); break;
        case EffectManifest::Resize::Divide: mw = round((double)w / divide), mh = round((double)h / divide); break;
        case EffectManifest::Resize::ShortSide:
            if (h <= w) mh = round(m.shortSide), mw = round((double)m.shortSide * w / h);
            else mw = round(m.shortSide), mh = round((double)m.shortSide * h / w);
            break;
    }
}

}  // namespace onnxfx
