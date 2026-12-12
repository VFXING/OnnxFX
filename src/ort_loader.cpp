#include "ort_loader.h"

#include <d3d12.h>
#include <dxgi.h>

#include "dml_provider_factory.h"

#include "log.h"

#pragma comment(lib, "version.lib")
#pragma comment(lib, "dxgi.lib")
#pragma comment(lib, "d3d12.lib")

namespace onnxfx {

static std::string fileVersion(const std::wstring& path) {
    DWORD dummy = 0;
    DWORD size = GetFileVersionInfoSizeW(path.c_str(), &dummy);
    if (!size) return "?";
    std::vector<char> buf(size);
    if (!GetFileVersionInfoW(path.c_str(), 0, size, buf.data())) return "?";
    VS_FIXEDFILEINFO* fi = nullptr;
    UINT len = 0;
    if (!VerQueryValueW(buf.data(), L"\\", (void**)&fi, &len) || !fi) return "?";
    char out[64];
    snprintf(out, sizeof(out), "%u.%u.%u.%u", HIWORD(fi->dwFileVersionMS), LOWORD(fi->dwFileVersionMS),
             HIWORD(fi->dwFileVersionLS), LOWORD(fi->dwFileVersionLS));
    return out;
}

static std::wstring modulePath(HMODULE m) {
    wchar_t p[MAX_PATH * 2] = {};
    GetModuleFileNameW(m, p, (DWORD)std::size(p));
    return p;
}

std::string describeModule(const wchar_t* name) {
    HMODULE m = GetModuleHandleW(name);
    if (!m) return narrow(name) + ": not loaded in this process";
    std::wstring p = modulePath(m);
    return narrow(name) + ": " + narrow(p) + " (file version " + fileVersion(p) + ")";
}

std::string describeHostOrt() { return describeModule(L"onnxruntime.dll"); }

std::string describeAdapters() {
    IDXGIFactory1* factory = nullptr;
    if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), (void**)&factory))) return "DXGI unavailable";
    std::string s;
    IDXGIAdapter1* a = nullptr;
    for (UINT i = 0; factory->EnumAdapters1(i, &a) != DXGI_ERROR_NOT_FOUND; ++i) {
        DXGI_ADAPTER_DESC1 d{};
        a->GetDesc1(&d);
        s += (i ? " | " : "") + std::to_string(i) + ": " + narrow(d.Description) + " (" +
             std::to_string(d.DedicatedVideoMemory >> 20) + " MB)";
        a->Release();
    }
    factory->Release();
    return s;
}

int bestAdapterIndex() {
    IDXGIFactory1* factory = nullptr;
    if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), (void**)&factory))) return -1;
    int best = -1;
    SIZE_T bestMem = 0;
    IDXGIAdapter1* a = nullptr;
    for (UINT i = 0; factory->EnumAdapters1(i, &a) != DXGI_ERROR_NOT_FOUND; ++i) {
        DXGI_ADAPTER_DESC1 d{};
        a->GetDesc1(&d);
        // Hardware only: the software adapter (Microsoft Basic Render Driver) runs DirectML on the
        // CPU, measured ~15x slower than ONNX Runtime's own CPU path. Integrated GPUs may report
        // little or no dedicated memory, so any hardware adapter beats none.
        if (!(d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) && (best < 0 || d.DedicatedVideoMemory > bestMem)) {
            bestMem = d.DedicatedVideoMemory;
            best = (int)i;
        }
        a->Release();
    }
    factory->Release();
    return best;
}

bool createDmlDevice(const std::wstring& dmlDllPath, int adapterIndex, DmlDevice& out, std::string& err) {
    HMODULE dml = LoadLibraryExW(dmlDllPath.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    if (!dml) {
        err = "cannot load " + narrow(dmlDllPath) + ", GetLastError=" + std::to_string(GetLastError());
        return false;
    }
    using CreateFn = HRESULT(WINAPI*)(ID3D12Device*, DML_CREATE_DEVICE_FLAGS, REFIID, void**);
    auto dmlCreate = reinterpret_cast<CreateFn>(GetProcAddress(dml, "DMLCreateDevice"));
    if (!dmlCreate) {
        err = "DMLCreateDevice not exported by " + narrow(dmlDllPath);
        return false;
    }
    IDXGIFactory1* factory = nullptr;
    IDXGIAdapter1* adapter = nullptr;
    if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), (void**)&factory)) ||
        factory->EnumAdapters1((UINT)adapterIndex, &adapter) == DXGI_ERROR_NOT_FOUND) {
        if (factory) factory->Release();
        err = "no DXGI adapter " + std::to_string(adapterIndex);
        return false;
    }
    DXGI_ADAPTER_DESC1 desc{};
    adapter->GetDesc1(&desc);
    factory->Release();
    ID3D12Device* d3d = nullptr;
    HRESULT hr = D3D12CreateDevice(adapter, D3D_FEATURE_LEVEL_11_0, __uuidof(ID3D12Device), (void**)&d3d);
    adapter->Release();
    if (FAILED(hr)) {
        err = "D3D12CreateDevice failed, hr=" + std::to_string((long)hr);
        return false;
    }
    D3D12_COMMAND_QUEUE_DESC qd{};
    qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    qd.Flags = D3D12_COMMAND_QUEUE_FLAG_DISABLE_GPU_TIMEOUT;
    ID3D12CommandQueue* queue = nullptr;
    hr = d3d->CreateCommandQueue(&qd, __uuidof(ID3D12CommandQueue), (void**)&queue);
    if (FAILED(hr)) {
        d3d->Release();
        err = "CreateCommandQueue failed, hr=" + std::to_string((long)hr);
        return false;
    }
    IDMLDevice* dev = nullptr;
    hr = dmlCreate(d3d, DML_CREATE_DEVICE_FLAG_NONE, __uuidof(IDMLDevice), (void**)&dev);
    d3d->Release();  // the queue and the DML device keep their own references
    if (FAILED(hr)) {
        queue->Release();
        err = "DMLCreateDevice failed, hr=" + std::to_string((long)hr);
        return false;
    }
    out.dmlDevice = dev;
    out.queue = queue;
    out.description = "own DirectML device on " + narrow(desc.Description) + " from " + narrow(modulePath(dml)) +
                      " (file version " + fileVersion(modulePath(dml)) + ")";
    return true;
}

bool loadOrt(const std::wstring& dllPath, OrtRuntime& rt, std::string& err) {
    // LOAD_WITH_ALTERED_SEARCH_PATH: dependencies resolve from the DLL's own folder first.
    // The file is renamed (onnxfx_ort.dll), so it can never alias a host's onnxruntime.dll.
    HMODULE m = LoadLibraryExW(dllPath.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    if (!m) {
        err = "LoadLibraryExW failed for " + narrow(dllPath) + ", GetLastError=" + std::to_string(GetLastError());
        return false;
    }
    using GetApiBaseFn = const OrtApiBase*(ORT_API_CALL*)();
    auto getBase = reinterpret_cast<GetApiBaseFn>(GetProcAddress(m, "OrtGetApiBase"));
    if (!getBase) {
        err = "OrtGetApiBase not exported by " + narrow(dllPath);
        return false;
    }
    const OrtApiBase* base = getBase();
    const OrtApi* api = base->GetApi(ORT_API_VERSION);
    if (!api) {
        err = std::string("DLL does not support ORT_API_VERSION ") + std::to_string(ORT_API_VERSION) +
              " (DLL reports " + base->GetVersionString() + ")";
        return false;
    }
    rt.module = m;
    rt.api = api;
    rt.version = base->GetVersionString();
    rt.loadedPath = modulePath(m);
    return true;
}

OnnxModel::~OnnxModel() {
    if (api_) {
        if (session_) api_->ReleaseSession(session_);
        if (env_) api_->ReleaseEnv(env_);
    }
}

bool OnnxModel::check(OrtStatus* s, std::string& err) {
    if (!s) return true;
    err = api_->GetErrorMessage(s);
    api_->ReleaseStatus(s);
    return false;
}

bool OnnxModel::open(const OrtRuntime& rt, const std::wstring& modelPath, const OpenOptions& opt, std::string& err) {
    api_ = rt.api;
    if (!env_ && !check(api_->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "onnxfx", &env_), err)) return false;
    OrtSessionOptions* opts = nullptr;
    if (!check(api_->CreateSessionOptions(&opts), err)) return false;
    api_->SetIntraOpNumThreads(opts, opt.cpuThreads);
    api_->SetSessionGraphOptimizationLevel(opts, ORT_ENABLE_ALL);
    provider_ = "CPU";
    bool ok = true;
    for (const auto& [name, value] : opt.fixedDims)
        if (!name.empty()) ok = ok && check(api_->AddFreeDimensionOverrideByName(opts, name.c_str(), value), err);
    if (opt.directML) {
        // DirectML EP requirements: no memory pattern, sequential execution.
        const void* p = nullptr;
        ok = check(api_->DisableMemPattern(opts), err) && check(api_->SetSessionExecutionMode(opts, ORT_SEQUENTIAL), err) &&
             check(api_->GetExecutionProviderApi("DML", ORT_API_VERSION, &p), err);
        if (ok) {
            auto dml = static_cast<const OrtDmlApi*>(p);
            if (opt.dmlDevice) {
                ok = check(dml->SessionOptionsAppendExecutionProvider_DML1(opts, (IDMLDevice*)opt.dmlDevice,
                                                                           (ID3D12CommandQueue*)opt.dmlQueue),
                           err);
                if (ok) provider_ = "DirectML(own device)";
            } else {
                ok = check(dml->SessionOptionsAppendExecutionProvider_DML(opts, opt.deviceId), err);
                if (ok) provider_ = "DirectML:" + std::to_string(opt.deviceId);
            }
        }
    }
    if (ok) ok = check(api_->CreateSession(env_, modelPath.c_str(), opts, &session_), err);
    api_->ReleaseSessionOptions(opts);
    if (!ok) return false;

    OrtAllocator* alloc = nullptr;
    if (!check(api_->GetAllocatorWithDefaultOptions(&alloc), err)) return false;
    char* name = nullptr;
    if (!check(api_->SessionGetInputName(session_, 0, alloc, &name), err)) return false;
    inName_ = name;
    api_->AllocatorFree(alloc, name);
    if (!check(api_->SessionGetOutputName(session_, 0, alloc, &name), err)) return false;
    outName_ = name;
    api_->AllocatorFree(alloc, name);
    return true;
}

bool OnnxModel::runRaw(const float* data, const std::vector<int64_t>& shape, std::vector<float>& out,
                       std::vector<int64_t>& outShape, std::string& err) {
    size_t count = 1;
    for (int64_t d : shape) count *= (size_t)d;
    OrtMemoryInfo* mem = nullptr;
    if (!check(api_->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mem), err)) return false;
    OrtValue* inVal = nullptr;
    bool ok = check(api_->CreateTensorWithDataAsOrtValue(mem, (void*)data, count * sizeof(float), shape.data(),
                                                         shape.size(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &inVal),
                    err);
    api_->ReleaseMemoryInfo(mem);
    if (!ok) return false;

    const char* inNames[] = {inName_.c_str()};
    const char* outNames[] = {outName_.c_str()};
    OrtValue* outVal = nullptr;
    ok = check(api_->Run(session_, nullptr, inNames, &inVal, 1, outNames, 1, &outVal), err);
    api_->ReleaseValue(inVal);
    if (!ok) return false;

    OrtTensorTypeAndShapeInfo* info = nullptr;
    size_t outCount = 0, rank = 0;
    ok = check(api_->GetTensorTypeAndShape(outVal, &info), err) && check(api_->GetTensorShapeElementCount(info, &outCount), err) &&
         check(api_->GetDimensionsCount(info, &rank), err);
    if (ok) {
        outShape.assign(rank, 0);
        ok = check(api_->GetDimensions(info, outShape.data(), rank), err);
    }
    if (info) api_->ReleaseTensorTypeAndShapeInfo(info);
    float* res = nullptr;
    if (ok) ok = check(api_->GetTensorMutableData(outVal, (void**)&res), err);
    if (ok) out.assign(res, res + outCount);
    api_->ReleaseValue(outVal);
    return ok;
}

bool OnnxModel::run(const std::vector<float>& in, int c, int h, int w, std::vector<float>& out, std::string& err) {
    std::vector<int64_t> outShape;
    if (!runRaw(in.data(), {1, c, h, w}, out, outShape, err)) return false;
    if (out.size() != in.size()) {
        err = "output has " + std::to_string(out.size()) + " elements, expected " + std::to_string(in.size());
        return false;
    }
    return true;
}

}  // namespace onnxfx
