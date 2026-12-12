#include "log.h"

#include <windows.h>

#include <chrono>
#include <cstdio>
#include <mutex>

namespace onnxfx {

std::string narrow(const std::wstring& w) {
    if (w.empty()) return {};
    int n = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), (int)w.size(), nullptr, 0, nullptr, nullptr);
    std::string s(n, '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.c_str(), (int)w.size(), s.data(), n, nullptr, nullptr);
    return s;
}

std::wstring logPath() {
    wchar_t tmp[MAX_PATH] = {};
    GetTempPathW(MAX_PATH, tmp);
    std::wstring dir = std::wstring(tmp) + L"OnnxFX";
    CreateDirectoryW(dir.c_str(), nullptr);
    return dir + L"\\onnxfx.log";
}

void log(const std::string& msg) {
    static std::mutex m;
    std::lock_guard<std::mutex> lock(m);
    SYSTEMTIME t;
    GetLocalTime(&t);
    FILE* f = _wfopen(logPath().c_str(), L"a");
    if (!f) return;
    fprintf(f, "%04d-%02d-%02d %02d:%02d:%02d.%03d [pid %lu] %s\n", t.wYear, t.wMonth, t.wDay, t.wHour,
            t.wMinute, t.wSecond, t.wMilliseconds, GetCurrentProcessId(), msg.c_str());
    fclose(f);
}

}  // namespace onnxfx
