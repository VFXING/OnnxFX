// Effect manifests: one folder per effect, holding manifest.json and the model file(s) it names.
// The format is documented in docs/manifest.md. Reading a manifest never touches ONNX Runtime,
// so it is safe during the host's plug-in scan.
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace onnxfx {

struct EffectManifest {
    std::wstring folder;     // folder holding manifest.json
    std::string id;          // [a-z0-9_-]; plug-in id is "com.onnxfx." + id
    std::string label;       // name shown in the host
    std::string group = "OnnxFX";
    // After Effects / Premiere Pro: which "OnnxFX Custom N" effect shows this model (1..4), 0 = none.
    // AE effects are fixed at build time, so user models borrow one of these slots.
    int adobeSlot = 0;
    std::string description, license, source;

    std::wstring modelGpu;   // absolute paths
    std::wstring modelCpu;   // same as modelGpu when the manifest names only one

    // "variants": several models behind one effect, picked with a popup (for example painting
    // styles). Each has its own GPU/CPU files; modelGpu/modelCpu are the first variant's.
    struct Variant {
        std::string name;
        std::wstring modelGpu, modelCpu;
        int divide = 0;  // > 0: overrides input.resize.divide for this variant
    };
    std::vector<Variant> variants;
    std::string variantLabel = "Style";

    enum class Resize { ShortSide, Fixed, Native, Divide } resize = Resize::ShortSide;
    int shortSide = 518, fixedW = 0, fixedH = 0, multipleOf = 1, divide = 1;
    std::array<float, 3> mean{0, 0, 0}, stdev{1, 1, 1};
    std::string dimBatch = "batch_size", dimHeight = "height", dimWidth = "width";
    bool pinDims = true;
    bool inputNHWC = false;  // "input.layout": "nhwc" (channels last, common in TensorFlow exports)
    float inputRange = 1;    // "input.range": pixels are 0..1 (1) or 0..255 (255) before mean/std
    bool inputBGR = false;   // "input.channel_order": "bgr" (OpenCV / Caffe models)
    // "input.mask": name of a second model input (inpainting). It gets 1 where the layer is not fully
    // opaque, 0 elsewhere; the effect keeps the opaque pixels and fills the rest from the model's RGB.
    std::string maskInput;
    int inputChannels = 3;   // "input.channels": 3 (colour) or 1 (grey: Rec. 601 luma, as OpenCV's BGR2GRAY)

    int outChannels = 1;     // 1 (grey or alpha), 3 (RGB), or the number of classes
    enum class Normalize { MinMax, Clamp, Sigmoid, None } normalize = Normalize::None;
    enum class View { Grey, Alpha } defaultView = View::Grey;

    // Segmentation: the output holds one score plane per class. The effect shows the softmax
    // probability of the class picked in the host, as a single-channel result.
    std::vector<std::string> classes;
    int defaultClass = 0;
    bool outputNHWC = false;  // "output.layout": "nhwc"
    std::string outputName;   // "output.name": which model output to read (default: output.index)
    int outputIndex = 0;      // "output.index"
    float outScale = 1, outOffset = 0;  // "output.scale", "output.offset": raw * scale + offset, before normalize
    bool outputBGR = false;   // "output.channel_order": "bgr" for 3-channel results

    // "pipeline": a built-in multi-model effect instead of one image-to-image model. "sam2_video" is
    // the object tracker (tracker.h): "model" is its image encoder, "pipeline.files" names the other
    // graphs and its constants file (absolute paths here).
    std::string pipeline;
    std::vector<std::pair<std::string, std::wstring>> pipelineFiles;
    std::wstring pipelineFile(const std::string& key) const {
        for (const auto& [k, p] : pipelineFiles)
            if (k == key) return p;
        return {};
    }
    bool isTracker() const { return pipeline == "sam2_video"; }

    bool isClasses() const { return !classes.empty(); }
    // The effect's popup: classes or variants (never both). defaultClass is its default.
    bool hasChoice() const { return isClasses() || !variants.empty(); }
    std::vector<std::string> choiceNames() const {
        if (isClasses()) return classes;
        std::vector<std::string> n;
        for (const Variant& v : variants) n.push_back(v.name);
        return n;
    }
    int choiceCount() const { return isClasses() ? (int)classes.size() : (int)variants.size(); }
    std::string choiceLabel() const { return isClasses() ? "Class" : variantLabel; }
    // Variant index for a popup value (0 without variants).
    int variantOf(int choice) const { return variants.empty() ? 0 : std::clamp(choice, 0, (int)variants.size() - 1); }
    const std::wstring& modelPath(bool gpu, int variant) const {
        if (variants.empty()) return gpu ? modelGpu : modelCpu;
        const Variant& v = variants[variantOf(variant)];
        return gpu ? v.modelGpu : v.modelCpu;
    }
    bool singleResult() const { return outChannels == 1 || isClasses(); }  // grey/alpha result

    // Shape of the input tensor for a model input of mw x mh.
    std::vector<int64_t> inputShape(int mw, int mh) const {
        return inputNHWC ? std::vector<int64_t>{1, mh, mw, inputChannels} : std::vector<int64_t>{1, inputChannels, mh, mw};
    }
};

// Reads and validates folder\manifest.json. On failure returns false and explains why in err.
bool loadManifest(const std::wstring& folder, EffectManifest& out, std::string& err);

struct DiscoveredEffects {
    std::vector<EffectManifest> effects;
    std::vector<std::string> problems;  // one line per skipped folder or duplicate id
};

// Every sub-folder of each root that holds a manifest.json. Earlier roots win on duplicate ids.
DiscoveredEffects discoverEffects(const std::vector<std::wstring>& roots);

// Model input size for a frame of w x h.
// The model input size for a w x h frame; variant (when >= 0) may override the resize with its own "divide".
void modelInputSize(const EffectManifest& m, int w, int h, int& mw, int& mh, int variant = -1);

}  // namespace onnxfx
