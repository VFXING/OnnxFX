// Effect manifests: one folder per effect, holding manifest.json and the model file(s) it names.
// The format is documented in docs/manifest.md. Reading a manifest never touches ONNX Runtime,
// so it is safe during the host's plug-in scan.
#pragma once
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
    std::string description, license, source;

    std::wstring modelGpu;   // absolute paths
    std::wstring modelCpu;   // same as modelGpu when the manifest names only one

    enum class Resize { ShortSide, Fixed, Native } resize = Resize::ShortSide;
    int shortSide = 518, fixedW = 0, fixedH = 0, multipleOf = 1;
    std::array<float, 3> mean{0, 0, 0}, stdev{1, 1, 1};
    std::string dimBatch = "batch_size", dimHeight = "height", dimWidth = "width";
    bool pinDims = true;
    bool inputNHWC = false;  // "input.layout": "nhwc" (channels last, common in TensorFlow exports)
    float inputRange = 1;    // "input.range": pixels are 0..1 (1) or 0..255 (255) before mean/std
    bool inputBGR = false;   // "input.channel_order": "bgr" (OpenCV / Caffe models)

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

    bool isClasses() const { return !classes.empty(); }
    bool singleResult() const { return outChannels == 1 || isClasses(); }  // grey/alpha result

    // Shape of the input tensor for a model input of mw x mh.
    std::vector<int64_t> inputShape(int mw, int mh) const {
        return inputNHWC ? std::vector<int64_t>{1, mh, mw, 3} : std::vector<int64_t>{1, 3, mh, mw};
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
void modelInputSize(const EffectManifest& m, int w, int h, int& mw, int& mh);

}  // namespace onnxfx
