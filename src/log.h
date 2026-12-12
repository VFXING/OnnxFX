// Tiny append-only diagnostic log: %TEMP%\OnnxFX\onnxfx.log
#pragma once
#include <string>

namespace onnxfx {
void log(const std::string& msg);
std::string narrow(const std::wstring& w);
std::wstring logPath();
}  // namespace onnxfx
