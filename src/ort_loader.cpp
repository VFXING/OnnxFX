#include "ort_loader.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include <d3d12.h>
#include <dxgi.h>
#include <dxgi1_4.h>

#include "dml_provider_factory.h"

#include "log.h"

#pragma comment(lib, "version.lib")
#pragma comment(lib, "dxgi.lib")
#pragma comment(lib, "d3d12.lib")

namespace onnxfx {

// IEEE half <-> float, round to nearest even; handles subnormals, infinities and NaN.
static uint16_t floatToHalf(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t mant = x & 0x7fffffu;
    const int exp = (int)((x >> 23) & 0xff);
    if (exp == 0xff) return (uint16_t)(sign | 0x7c00u | (mant ? 0x200u : 0));
    int e = exp - 127 + 15;
    if (e >= 0x1f) return (uint16_t)(sign | 0x7c00u);
    if (e <= 0) {
        if (e < -10) return (uint16_t)sign;
        mant |= 0x800000u;
        const int shift = 14 - e;
        uint32_t h = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1), half = 1u << (shift - 1);
        if (rem > half || (rem == half && (h & 1))) ++h;
        return (uint16_t)(sign | h);
    }
    uint32_t h = ((uint32_t)e << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1))) ++h;  // may carry into the exponent: still correct
    return (uint16_t)(sign | h);
}

static float halfToFloat(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    int exp = (h >> 10) & 0x1f;
    uint32_t mant = h & 0x3ffu, x;
    if (exp == 0) {
        if (!mant) x = sign;
        else {
            exp = 1;
            while (!(mant & 0x400u)) mant <<= 1, --exp;
            mant &= 0x3ffu;
            x = sign | ((uint32_t)(exp - 15 + 127) << 23) | (mant << 13);
        }
    } else if (exp == 0x1f) x = sign | 0x7f800000u | (mant << 13);
    else x = sign | ((uint32_t)(exp - 15 + 127) << 23) | (mant << 13);
    float f;
    memcpy(&f, &x, 4);
    return f;
}

static const char* typeName(int t) {
    switch (t) {
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT: return "float32";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16: return "float16";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE: return "float64";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8: return "uint8";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8: return "int8";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32: return "int32";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64: return "int64";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL: return "bool";
        default: return "other";
    }
}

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
    IDXGIAdapter3* adapter3 = nullptr;
    if (SUCCEEDED(hr) && FAILED(adapter->QueryInterface(__uuidof(IDXGIAdapter3), (void**)&adapter3))) adapter3 = nullptr;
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
    out.adapter = adapter3;  // kept for the life of the process, like the device
    out.description = "own DirectML device on " + narrow(desc.Description) + " from " + narrow(modulePath(dml)) +
                      " (file version " + fileVersion(modulePath(dml)) + ")";
    return true;
}

bool gpuMemoryInfo(const DmlDevice& dev, uint64_t& usage, uint64_t& budget) {
    if (!dev.adapter) return false;
    DXGI_QUERY_VIDEO_MEMORY_INFO info{};
    if (FAILED(static_cast<IDXGIAdapter3*>(dev.adapter)->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info))) return false;
    usage = info.CurrentUsage, budget = info.Budget;
    return budget > 0;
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
    if (!env_ && !check(api_->CreateEnv(ORT_LOGGING_LEVEL_ERROR, "onnxfx", &env_), err)) return false;  // warnings (e.g. weights listed as graph inputs in old exports) would go to the host's console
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
    // Name, element type and declared dims of input or output i.
    auto io = [&](bool input, size_t i, std::string& nm, int& type, std::vector<int64_t>& dims) {
        char* name = nullptr;
        if (!check(input ? api_->SessionGetInputName(session_, i, alloc, &name) : api_->SessionGetOutputName(session_, i, alloc, &name), err))
            return false;
        nm = name;
        api_->AllocatorFree(alloc, name);
        OrtTypeInfo* ti = nullptr;
        if (!check(input ? api_->SessionGetInputTypeInfo(session_, i, &ti) : api_->SessionGetOutputTypeInfo(session_, i, &ti), err))
            return false;
        const OrtTensorTypeAndShapeInfo* tsi = nullptr;
        ONNXTensorElementDataType et = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
        size_t rank = 0;
        bool ok = check(api_->CastTypeInfoToTensorInfo(ti, &tsi), err) && tsi && check(api_->GetTensorElementType(tsi, &et), err) &&
                  check(api_->GetDimensionsCount(tsi, &rank), err);
        if (ok) {
            dims.assign(rank, 0);
            ok = check(api_->GetDimensions(tsi, dims.data(), rank), err);
        }
        api_->ReleaseTypeInfo(ti);
        if (!ok && err.empty()) err = std::string(input ? "input " : "output ") + nm + " is not a tensor";
        type = (int)et;
        return ok;
    };
    auto shapeText = [](const std::vector<int64_t>& d) {
        std::string s = "[";
        for (size_t i = 0; i < d.size(); ++i) s += (i ? "," : "") + (d[i] < 0 ? std::string("?") : std::to_string(d[i]));
        return s + "]";
    };
    size_t nIn = 0, nOut = 0;
    if (!check(api_->SessionGetInputCount(session_, &nIn), err) || !check(api_->SessionGetOutputCount(session_, &nOut), err)) return false;
    describe_.clear(), inName_.clear(), maskName_.clear(), inTypes_.clear();
    for (size_t i = 0; i < nIn; ++i) {
        std::string nm;
        int t;
        std::vector<int64_t> d;
        if (!io(true, i, nm, t, d)) return false;
        describe_ += (i ? ", " : "inputs: ") + nm + " " + typeName(t) + shapeText(d);
        inTypes_.push_back({nm, t});
        if (!opt.maskInput.empty() && nm == opt.maskInput) maskName_ = nm, maskType_ = t, maskDims_ = d;
        else if (inName_.empty() || i == 0) inName_ = nm, inType_ = t, inDims_ = d;
    }
    if (opt.multiIO) {
        for (size_t i = 0; i < nOut; ++i) {
            std::string nm;
            int t;
            std::vector<int64_t> d;
            if (!io(false, i, nm, t, d)) return false;
            describe_ += std::string(i ? ", " : "; outputs: ") + nm + " " + typeName(t) + shapeText(d);
        }
        return true;
    }
    if (!opt.maskInput.empty()) {
        if (nIn != 2 || maskName_.empty()) {
            err = "the manifest names a mask input \"" + opt.maskInput + "\": the model needs exactly two inputs, the image and that one (" +
                  describe_ + ")";
            return false;
        }
        if (maskType_ != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT && maskType_ != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
            err = std::string("the mask input must be float32 or float16, it is ") + typeName(maskType_);
            return false;
        }
        if (maskDims_.size() != inDims_.size()) {
            err = "the mask input " + shapeText(maskDims_) + " must have as many dimensions as the image " + shapeText(inDims_);
            return false;
        }
    } else if (nIn != 1) {
        err = "the model has " + std::to_string(nIn) + " inputs (" + describe_ + "); OnnxFX feeds exactly one image " +
              "(an inpainting model's mask input can be named with \"input.mask\")";
        return false;
    }
    if (inType_ != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT && inType_ != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 &&
        inType_ != ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE && inType_ != ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8 &&
        inType_ != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8) {
        err = std::string("unsupported input type ") + typeName(inType_);
        return false;
    }
    if (inDims_.size() != 3 && inDims_.size() != 4) {
        err = "the input must have 3 or 4 dimensions, it has " + std::to_string(inDims_.size()) + " " + shapeText(inDims_);
        return false;
    }
    int pick = -1;
    for (size_t i = 0; i < nOut; ++i) {
        std::string nm;
        int t;
        std::vector<int64_t> d;
        if (!io(false, i, nm, t, d)) return false;
        describe_ += std::string(i ? ", " : "; outputs: ") + nm + " " + typeName(t) + shapeText(d);
        if (opt.outputName.empty() ? (int)i == opt.outputIndex : nm == opt.outputName) pick = (int)i, outName_ = nm;
    }
    if (pick < 0) {
        err = (opt.outputName.empty() ? "no output number " + std::to_string(opt.outputIndex) : "no output named \"" + opt.outputName + "\"") +
              " (" + describe_ + ")";
        return false;
    }
    return true;
}

bool OnnxModel::fixedInputSize(bool nhwc, int& w, int& h) const {
    if (inDims_.size() < 3) return false;
    const size_t r = inDims_.size();
    const int64_t hh = nhwc ? inDims_[r - 3] : inDims_[r - 2], ww = nhwc ? inDims_[r - 2] : inDims_[r - 1];
    if (hh <= 0 || ww <= 0) return false;
    w = (int)ww, h = (int)hh;
    return true;
}

bool OnnxModel::runRaw(const float* data, const std::vector<int64_t>& shape, std::vector<float>& out,
                       std::vector<int64_t>& outShape, std::string& err, const float* mask) {
    size_t count = 1;
    for (int64_t d : shape) count *= (size_t)d;
    std::vector<int64_t> feedShape = shape;
    if (inDims_.size() == 3 && feedShape.size() == 4 && feedShape[0] == 1) feedShape.erase(feedShape.begin());
    // Convert to the model's input type.
    std::vector<uint8_t> conv;
    const void* feed = data;
    size_t bytes = count * sizeof(float);
    switch (inType_) {
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16: {
            conv.resize(count * 2);
            auto* p = (uint16_t*)conv.data();
            for (size_t i = 0; i < count; ++i) p[i] = floatToHalf(data[i]);
            feed = p, bytes = count * 2;
            break;
        }
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE: {
            conv.resize(count * 8);
            auto* p = (double*)conv.data();
            for (size_t i = 0; i < count; ++i) p[i] = data[i];
            feed = p, bytes = count * 8;
            break;
        }
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8: {
            const bool u = inType_ == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
            conv.resize(count);
            for (size_t i = 0; i < count; ++i) {
                const float v = std::round(data[i]);
                conv[i] = u ? (uint8_t)std::clamp(v, 0.0f, 255.0f) : (uint8_t)(int8_t)std::clamp(v, -128.0f, 127.0f);
            }
            feed = conv.data(), bytes = count;
            break;
        }
        default: break;
    }
    OrtMemoryInfo* mem = nullptr;
    if (!check(api_->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mem), err)) return false;
    OrtValue* inVal = nullptr;
    bool ok = check(api_->CreateTensorWithDataAsOrtValue(mem, (void*)feed, bytes, feedShape.data(), feedShape.size(),
                                                         (ONNXTensorElementDataType)inType_, &inVal),
                    err);
    api_->ReleaseMemoryInfo(mem);
    if (!ok) return false;

    // The mask: one channel, the image's layout and size (NCHW [1,1,h,w] or NHWC [1,h,w,1]).
    OrtValue* maskVal = nullptr;
    std::vector<uint16_t> maskHalf;
    if (!maskName_.empty()) {
        if (!mask) {
            api_->ReleaseValue(inVal);
            err = "the model needs a mask";
            return false;
        }
        std::vector<int64_t> ms = feedShape;
        const size_t r = ms.size();
        const bool nhwc = r >= 3 && ms[r - 1] <= 4 && ms[r - 3] > 4;
        (nhwc ? ms[r - 1] : ms[r - 3]) = 1;
        size_t mc = 1;
        for (int64_t d : ms) mc *= (size_t)d;
        const void* mfeed = mask;
        size_t mbytes = mc * sizeof(float);
        if (maskType_ == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
            maskHalf.resize(mc);
            for (size_t i = 0; i < mc; ++i) maskHalf[i] = floatToHalf(mask[i]);
            mfeed = maskHalf.data(), mbytes = mc * 2;
        }
        if (!check(api_->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mem), err)) {
            api_->ReleaseValue(inVal);
            return false;
        }
        ok = check(api_->CreateTensorWithDataAsOrtValue(mem, (void*)mfeed, mbytes, ms.data(), ms.size(), (ONNXTensorElementDataType)maskType_,
                                                        &maskVal),
                   err);
        api_->ReleaseMemoryInfo(mem);
        if (!ok) {
            api_->ReleaseValue(inVal);
            return false;
        }
    }
    const char* inNames[] = {inName_.c_str(), maskName_.c_str()};
    const OrtValue* inVals[] = {inVal, maskVal};
    const char* outNames[] = {outName_.c_str()};
    OrtValue* outVal = nullptr;
    ok = check(api_->Run(session_, nullptr, inNames, inVals, maskVal ? 2 : 1, outNames, 1, &outVal), err);
    api_->ReleaseValue(inVal);
    if (maskVal) api_->ReleaseValue(maskVal);
    if (!ok) return false;

    ok = readOutput(outVal, out, outShape, err);
    api_->ReleaseValue(outVal);
    return ok;
}

// An output tensor as float, with its shape.
bool OnnxModel::readOutput(OrtValue* outVal, std::vector<float>& out, std::vector<int64_t>& outShape, std::string& err) {
    OrtTensorTypeAndShapeInfo* info = nullptr;
    size_t outCount = 0, rank = 0;
    ONNXTensorElementDataType et = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
    bool ok = check(api_->GetTensorTypeAndShape(outVal, &info), err) && check(api_->GetTensorShapeElementCount(info, &outCount), err) &&
         check(api_->GetDimensionsCount(info, &rank), err) && check(api_->GetTensorElementType(info, &et), err);
    if (ok) {
        outShape.assign(rank, 0);
        ok = check(api_->GetDimensions(info, outShape.data(), rank), err);
    }
    if (info) api_->ReleaseTensorTypeAndShapeInfo(info);
    void* res = nullptr;
    if (ok) ok = check(api_->GetTensorMutableData(outVal, &res), err);
    if (ok) {
        out.resize(outCount);
        auto conv = [&](auto* p) { for (size_t i = 0; i < outCount; ++i) out[i] = (float)p[i]; };
        switch (et) {
            case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT: memcpy(out.data(), res, outCount * sizeof(float)); break;
            case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16:
                for (size_t i = 0; i < outCount; ++i) out[i] = halfToFloat(((const uint16_t*)res)[i]);
                break;
            case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE: conv((const double*)res); break;
            case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8: conv((const uint8_t*)res); break;
            case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8: conv((const int8_t*)res); break;
            case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32: conv((const int32_t*)res); break;
            case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64: conv((const int64_t*)res); break;
            case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL: conv((const bool*)res); break;
            default: err = std::string("unsupported output type ") + typeName(et), ok = false;
        }
    }
    return ok;
}

bool OnnxModel::runNamed(const std::vector<const NamedTensor*>& in, const std::vector<std::string>& outNames, std::vector<NamedTensor>& out,
                         std::string& err) {
    OrtMemoryInfo* mem = nullptr;
    if (!check(api_->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mem), err)) return false;
    std::vector<OrtValue*> vals;
    std::vector<std::vector<uint8_t>> conv(in.size());  // converted copies, alive until Run returns
    std::vector<const char*> inNames;
    bool ok = true;
    for (size_t i = 0; i < in.size() && ok; ++i) {
        const NamedTensor& t = *in[i];
        int type = -1;
        for (const auto& [nm, ty] : inTypes_)
            if (nm == t.name) type = ty;
        if (type < 0) {
            err = "the model has no input \"" + t.name + "\" (" + describe_ + ")";
            ok = false;
            break;
        }
        size_t count = 1;
        for (int64_t d : t.shape) count *= (size_t)d;
        const bool isInt = !t.ints.empty();
        if ((isInt ? t.ints.size() : t.data.size()) != count) {
            err = "input " + t.name + ": " + std::to_string(isInt ? t.ints.size() : t.data.size()) + " values for a shape of " +
                  std::to_string(count);
            ok = false;
            break;
        }
        const void* feed = nullptr;
        size_t bytes = 0;
        std::vector<uint8_t>& c = conv[i];
        if (type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT && !isInt) {
            feed = t.data.data(), bytes = count * 4;
        } else if (type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 && !isInt) {
            c.resize(count * 2);
            for (size_t k = 0; k < count; ++k) ((uint16_t*)c.data())[k] = floatToHalf(t.data[k]);
            feed = c.data(), bytes = count * 2;
        } else if (type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32 && isInt) {
            feed = t.ints.data(), bytes = count * 4;
        } else if (type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 && isInt) {
            c.resize(count * 8);
            for (size_t k = 0; k < count; ++k) ((int64_t*)c.data())[k] = t.ints[k];
            feed = c.data(), bytes = count * 8;
        } else {
            err = "input " + t.name + ": cannot feed " + (isInt ? "integers" : "floats") + " to " + typeName(type);
            ok = false;
            break;
        }
        OrtValue* v = nullptr;
        ok = check(api_->CreateTensorWithDataAsOrtValue(mem, (void*)feed, bytes, t.shape.data(), t.shape.size(),
                                                        (ONNXTensorElementDataType)type, &v),
                   err);
        if (ok) vals.push_back(v), inNames.push_back(t.name.c_str());
    }
    api_->ReleaseMemoryInfo(mem);
    std::vector<const char*> on;
    for (const std::string& n : outNames) on.push_back(n.c_str());
    std::vector<OrtValue*> outVals(outNames.size(), nullptr);
    if (ok) ok = check(api_->Run(session_, nullptr, inNames.data(), (const OrtValue* const*)vals.data(), vals.size(), on.data(), on.size(),
                                 outVals.data()),
                       err);
    for (OrtValue* v : vals) api_->ReleaseValue(v);
    out.resize(outNames.size());
    for (size_t i = 0; i < outVals.size(); ++i) {
        if (ok) {
            out[i].name = outNames[i];
            ok = readOutput(outVals[i], out[i].data, out[i].shape, err);
        }
        if (outVals[i]) api_->ReleaseValue(outVals[i]);
    }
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
