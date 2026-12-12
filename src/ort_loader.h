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
    std::string description;
};
bool createDmlDevice(const std::wstring& dmlDllPath, int adapterIndex, DmlDevice& out, std::string& err);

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
};

class OnnxModel {
public:
    ~OnnxModel();
    bool open(const OrtRuntime& rt, const std::wstring& modelPath, const OpenOptions& opt, std::string& err);
    bool open(const OrtRuntime& rt, const std::wstring& modelPath, std::string& err) {
        return open(rt, modelPath, OpenOptions{}, err);
    }
    // Generic float tensor in, first output out (with its shape).
    bool runRaw(const float* data, const std::vector<int64_t>& shape, std::vector<float>& out,
                std::vector<int64_t>& outShape, std::string& err);
    // NCHW [1, c, h, w] in, same-sized tensor out.
    bool run(const std::vector<float>& in, int c, int h, int w, std::vector<float>& out, std::string& err);
    bool isOpen() const { return session_ != nullptr; }
    const std::string& provider() const { return provider_; }

private:
    bool check(OrtStatus* s, std::string& err);
    const OrtApi* api_ = nullptr;
    OrtEnv* env_ = nullptr;
    OrtSession* session_ = nullptr;
    std::string inName_, outName_, provider_ = "CPU";
};

}  // namespace onnxfx
