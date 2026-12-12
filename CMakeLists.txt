cmake_minimum_required(VERSION 3.20)
project(OnnxFX LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# Static CRT for our own code: the plug-in must not depend on the host's msvcp140 version.
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")

set(ORT_DIR "${CMAKE_SOURCE_DIR}/third_party/onnxruntime" CACHE PATH "ONNX Runtime package (include/ + bin/)")
set(OFX_INCLUDE_DIR "${CMAKE_SOURCE_DIR}/third_party/openfx/include")

if(NOT EXISTS "${ORT_DIR}/include/onnxruntime_c_api.h")
  message(FATAL_ERROR "ONNX Runtime not found in ${ORT_DIR}. Run scripts/setup_deps.ps1 first.")
endif()

add_compile_definitions(WIN32 WIN64 NOMINMAX UNICODE _UNICODE)

# Shared core: private ORT loader + log. No link against onnxruntime.lib on purpose.
add_library(onnxfx_core STATIC src/ort_loader.cpp src/log.cpp)
target_include_directories(onnxfx_core PUBLIC src "${ORT_DIR}/include")

# OpenFX plug-in
add_library(OnnxFX MODULE src/plugin.cpp)
target_include_directories(OnnxFX PRIVATE "${OFX_INCLUDE_DIR}")
target_link_libraries(OnnxFX PRIVATE onnxfx_core)
set_target_properties(OnnxFX PROPERTIES PREFIX "" SUFFIX ".ofx")

set(BUNDLE "${CMAKE_BINARY_DIR}/bundle/OnnxFX.ofx.bundle")
add_custom_command(TARGET OnnxFX POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E make_directory "${BUNDLE}/Contents/Win64" "${BUNDLE}/Contents/Resources"
  COMMAND ${CMAKE_COMMAND} -E copy "$<TARGET_FILE:OnnxFX>" "${BUNDLE}/Contents/Win64/OnnxFX.ofx"
  # Renamed private runtime: can never alias a host's onnxruntime.dll
  COMMAND ${CMAKE_COMMAND} -E copy "${ORT_DIR}/bin/onnxruntime.dll" "${BUNDLE}/Contents/Win64/onnxfx_ort.dll"
  # Our own DirectML under a private name: we create the DirectML device from it ourselves,
  # so ORT never resolves "DirectML.dll" by name (Resolve has its own 1.12 loaded).
  COMMAND ${CMAKE_COMMAND} -E remove -f "${BUNDLE}/Contents/Win64/DirectML.dll"
  COMMAND ${CMAKE_COMMAND} -E copy "${ORT_DIR}/bin/DirectML.dll" "${BUNDLE}/Contents/Win64/onnxfx_dml.dll"
  COMMAND ${CMAKE_COMMAND} -E copy "${CMAKE_SOURCE_DIR}/models/invert.onnx" "${BUNDLE}/Contents/Resources/invert.onnx"
  COMMENT "Assembling OnnxFX.ofx.bundle")

# Depth Anything V2 Small (Apache-2.0), downloaded by scripts/get_models.ps1. Optional: without it the
# Depth effect passes the image through and logs why.
foreach(model depth_v2_small_fp16.onnx depth_v2_small_fp32.onnx)
  if(EXISTS "${CMAKE_SOURCE_DIR}/models/${model}")
    add_custom_command(TARGET OnnxFX POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_if_different "${CMAKE_SOURCE_DIR}/models/${model}" "${BUNDLE}/Contents/Resources/${model}")
  else()
    message(STATUS "models/${model} not found (run scripts/get_models.ps1); Depth effect will pass through")
  endif()
endforeach()

# Out-of-host isolation test
add_executable(coexist_test tests/coexist_test.cpp)
target_link_libraries(coexist_test PRIVATE onnxfx_core)

# Depth benchmark (same runtime path as the plug-in)
add_executable(bench_depth tests/bench_depth.cpp)
target_link_libraries(bench_depth PRIVATE onnxfx_core)
