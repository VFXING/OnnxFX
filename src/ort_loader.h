// Loads a PRIVATE copy of ONNX Runtime by full path, using only the C API
// through GetProcAddress. Nothing links against onnxruntime.lib, so the
// plug-in never binds to a host's own onnxruntime.dll (Resolve 20.1 ships 1.13,
// After Effects 2027 ships 1.24).
#pragma once
#include <windows.h>

#include <cstdint>
#include <string>
#include <vector>

#include "onnxruntime_c_api.h"

namespace onnxfx {

struct OrtRuntime {
    HMODULE module = nullptr;
    const OrtApi* api = nullptr;
    std::string version;      // reported by the loaded DLL
    std::wstring loadedPath;  // GetModuleFileName of the loaded DLL
};

// dllPath must be absolute. Returns false and fills err on failure.
bool loadOrt(const std::wstring& dllPath, OrtRuntime& rt, std::string& err);

// A DirectML device created from OUR DirectML copy, loaded under a private name (onnxfx_dml.dll).
// ONNX Runtime imports exactly one DirectML function (DMLCreateDevice1, by ordinal) and calls it only
// when it creates the device itself. Handing it this device instead means ORT never resolves
// "DirectML.dll" by name, so a host's own copy (Resolve 20.1 has DirectML 1.12 loaded) is never used.
struct DmlDevice {
    void* dmlDevice = nullptr;  // IDMLDevice*
    void* queue = nullptr;      // ID3D12CommandQueue*
    void* adapter = nullptr;    // IDXGIAdapter3*, for gpuMemoryInfo (null on Windows without DXGI 1.4)
    std::string description;
};
bool createDmlDevice(const std::wstring& dmlDllPath, int adapterIndex, DmlDevice& out, std::string& err);
// This process's use of the device's dedicated video memory, and the budget Windows gives it (bytes).
bool gpuMemoryInfo(const DmlDevice& dev, uint64_t& usage, uint64_t& budget);

// Describes the module with this base name in the current process (path + file version).
std::string describeModule(const wchar_t* name);
std::string describeHostOrt();

// Lists DXGI adapters (index: name, dedicated VRAM) for choosing the DirectML device.
std::string describeAdapters();
// DXGI index of the hardware adapter with the most dedicated VRAM (the discrete GPU on most PCs),
// or -1 if there is no hardware adapter (then use the CPU, not the software adapter).
int bestAdapterIndex();

struct OpenOptions {
    bool directML = false;
    int deviceId = 0;               // used only when dmlDevice is null (ORT creates the device)
    void* dmlDevice = nullptr;      // IDMLDevice* from createDmlDevice (preferred)
    void* dmlQueue = nullptr;       // ID3D12CommandQueue* from createDmlDevice
    int cpuThreads = 4;
    // Pin symbolic input dimensions (e.g. {"height", 518}). DirectML runs much faster on static shapes.
    std::vector<std::pair<std::string, int64_t>> fixedDims;
    // Which output to read: by name if set, else by index.
    std::string outputName;
    int outputIndex = 0;
    // Name of a second input that gets a mask (inpainting models); empty: the model has one input.
    std::string maskInput;
    // Any number of named inputs and outputs, run with runNamed (multi-graph pipelines such as the
    // SAM 2 tracker). The single-image checks are skipped.
    bool multiIO = false;
};

// A named tensor for OnnxModel::runNamed. Inputs give data (converted to the model's float or
// float16 type) or ints (converted to its int32 or int64 type); outputs come back as data.
struct NamedTensor {
    std::string name;
    std::vector<int64_t> shape;
    std::vector<float> data;
    std::vector<int32_t> ints;
};

class OnnxModel {
public:
    ~OnnxModel();
    bool open(const OrtRuntime& rt, const std::wstring& modelPath, const OpenOptions& opt, std::string& err);
    bool open(const OrtRuntime& rt, const std::wstring& modelPath, std::string& err) {
        return open(rt, modelPath, OpenOptions{}, err);
    }
    // Float tensor in (converted to the model's input type: float, float16, double, uint8, int8),
    // the chosen output out as float (with its shape). A rank-4 shape [1, ...] is fed as rank 3 to a
    // model whose input has no batch dimension.
    bool runRaw(const float* data, const std::vector<int64_t>& shape, std::vector<float>& out,
                std::vector<int64_t>& outShape, std::string& err, const float* mask = nullptr);
    // NCHW [1, c, h, w] in, same-sized tensor out.
    bool run(const std::vector<float>& in, int c, int h, int w, std::vector<float>& out, std::string& err);
    // multiIO models: the inputs by name, the named outputs read back as float.
    bool runNamed(const std::vector<const NamedTensor*>& in, const std::vector<std::string>& outNames, std::vector<NamedTensor>& out,
                  std::string& err);
    bool isOpen() const { return session_ != nullptr; }
    const std::string& provider() const { return provider_; }
    // The model's input dimensions as declared (-1 where symbolic), and its element type.
    const std::vector<int64_t>& inputDims() const { return inDims_; }
    // True when the declared input has fixed spatial size; w and h receive it.
    bool fixedInputSize(bool nhwc, int& w, int& h) const;
    // One line: input and output names, types and shapes.
    std::string describe() const { return describe_; }

private:
    bool check(OrtStatus* s, std::string& err);
    const OrtApi* api_ = nullptr;
    OrtEnv* env_ = nullptr;
    OrtSession* session_ = nullptr;
    std::string inName_, outName_, provider_ = "CPU", describe_;
    std::vector<int64_t> inDims_, maskDims_;
    int inType_ = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, maskType_ = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    std::string maskName_;
    std::vector<std::pair<std::string, int>> inTypes_;  // every input's name and element type (multiIO)
    bool readOutput(OrtValue* v, std::vector<float>& out, std::vector<int64_t>& shape, std::string& err);
};

}  // namespace onnxfx
