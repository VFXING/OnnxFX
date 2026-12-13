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

# Shared core: private ORT loader, manifests, log. No link against onnxruntime.lib on purpose.
add_library(onnxfx_core STATIC src/ort_loader.cpp src/manifest.cpp src/log.cpp src/engine.cpp src/tracker.cpp)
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
  # Effects: one folder per effect (manifest.json + model files). Folders whose model files are
  # missing are skipped by the plug-in at scan time, with the reason in the log.
  COMMAND ${CMAKE_COMMAND} -E copy_directory_if_different "${CMAKE_SOURCE_DIR}/effects" "${BUNDLE}/Contents/Resources/effects"
  COMMENT "Assembling OnnxFX.ofx.bundle")

# Out-of-host isolation test
add_executable(coexist_test tests/coexist_test.cpp)
target_link_libraries(coexist_test PRIVATE onnxfx_core)

# Runs one effect outside a host, through the same runtime path and processing as the plug-in
add_executable(bench_effect tests/bench_effect.cpp)
target_link_libraries(bench_effect PRIVATE onnxfx_core)

# Object tracker outside a host (SAM 2 video)
add_executable(track_test tests/track_test.cpp)
target_link_libraries(track_test PRIVATE onnxfx_core)

# Manifest parsing and validation
add_executable(manifest_test tests/manifest_test.cpp)
target_link_libraries(manifest_test PRIVATE onnxfx_core)

# After Effects / Premiere Pro plug-in (needs the AE SDK; skipped without it)
set(AE_SDK_DIR "$ENV{USERPROFILE}/Downloads/ae25.6_61.64bit.AfterEffectsSDK.zstd/after-effects-sdk-main/Examples"
    CACHE PATH "After Effects SDK Examples folder (Headers/, Util/, Resources/)")
if(EXISTS "${AE_SDK_DIR}/Headers/AE_Effect.h")
  # PiPL: preprocess the .r, convert with PiPLtool, preprocess again into a .rc (the SDK's method)
  set(PIPL_DIR "${CMAKE_BINARY_DIR}/pipl")
  file(MAKE_DIRECTORY "${PIPL_DIR}")
  add_custom_command(OUTPUT "${PIPL_DIR}/onnxfx_ae.rc"
    COMMAND "${CMAKE_CXX_COMPILER}" /nologo /I "${AE_SDK_DIR}/Headers" /EP /P "/Fi${PIPL_DIR}/onnxfx_ae.rr" /Tc "${CMAKE_SOURCE_DIR}/src/ae/onnxfx_ae.r"
    COMMAND "${AE_SDK_DIR}/Resources/PiPLtool.exe" "${PIPL_DIR}/onnxfx_ae.rr" "${PIPL_DIR}/onnxfx_ae.rrc"
    COMMAND "${CMAKE_CXX_COMPILER}" /nologo /D MSWindows /EP /P "/Fi${PIPL_DIR}/onnxfx_ae.rc" /Tc "${PIPL_DIR}/onnxfx_ae.rrc"
    DEPENDS "${CMAKE_SOURCE_DIR}/src/ae/onnxfx_ae.r"
    COMMENT "Compiling the PiPL"
    VERBATIM)
  add_library(OnnxFX_AE MODULE src/ae/ae_plugin.cpp "${PIPL_DIR}/onnxfx_ae.rc")
  target_include_directories(OnnxFX_AE PRIVATE "${AE_SDK_DIR}/Headers" "${AE_SDK_DIR}/Headers/SP" "${AE_SDK_DIR}/Util"
                             "${AE_SDK_DIR}/Resources")
  target_compile_definitions(OnnxFX_AE PRIVATE MSWindows)
  target_link_libraries(OnnxFX_AE PRIVATE onnxfx_core)
  set_target_properties(OnnxFX_AE PROPERTIES PREFIX "" OUTPUT_NAME "OnnxFX" SUFFIX ".aex")

  # build/ae/OnnxFX: the folder to put in a plug-in folder AE and Premiere scan (e.g. MediaCore)
  set(AE_OUT "${CMAKE_BINARY_DIR}/ae/OnnxFX")
  add_custom_command(TARGET OnnxFX_AE POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory "${AE_OUT}/effects"
    COMMAND ${CMAKE_COMMAND} -E copy "$<TARGET_FILE:OnnxFX_AE>" "${AE_OUT}/OnnxFX.aex"
    # .bin, not .dll: Premiere Pro loads every .dll in its plug-in folders while scanning
    COMMAND ${CMAKE_COMMAND} -E remove -f "${AE_OUT}/onnxfx_ort.dll" "${AE_OUT}/onnxfx_dml.dll"
    COMMAND ${CMAKE_COMMAND} -E copy "${ORT_DIR}/bin/onnxruntime.dll" "${AE_OUT}/onnxfx_ort.bin"
    COMMAND ${CMAKE_COMMAND} -E copy "${ORT_DIR}/bin/DirectML.dll" "${AE_OUT}/onnxfx_dml.bin"
    COMMAND ${CMAKE_COMMAND} -E copy_directory_if_different "${CMAKE_SOURCE_DIR}/effects/depth" "${AE_OUT}/effects/depth"
    COMMAND ${CMAKE_COMMAND} -E copy_directory_if_different "${CMAKE_SOURCE_DIR}/effects/matte" "${AE_OUT}/effects/matte"
    COMMAND ${CMAKE_COMMAND} -E copy_directory_if_different "${CMAKE_SOURCE_DIR}/effects/selfie" "${AE_OUT}/effects/selfie"
    COMMAND ${CMAKE_COMMAND} -E copy_directory_if_different "${CMAKE_SOURCE_DIR}/effects/lineart" "${AE_OUT}/effects/lineart"
    COMMAND ${CMAKE_COMMAND} -E copy_directory_if_different "${CMAKE_SOURCE_DIR}/effects/object" "${AE_OUT}/effects/object"
    COMMAND ${CMAKE_COMMAND} -E copy_directory_if_different "${CMAKE_SOURCE_DIR}/effects/style" "${AE_OUT}/effects/style"
    COMMAND ${CMAKE_COMMAND} -E copy_directory_if_different "${CMAKE_SOURCE_DIR}/effects/edges" "${AE_OUT}/effects/edges"
    COMMAND ${CMAKE_COMMAND} -E copy_directory_if_different "${CMAKE_SOURCE_DIR}/effects/sky" "${AE_OUT}/effects/sky"
    COMMAND ${CMAKE_COMMAND} -E copy_directory_if_different "${CMAKE_SOURCE_DIR}/effects/remove" "${AE_OUT}/effects/remove"
    COMMAND ${CMAKE_COMMAND} -E copy_directory_if_different "${CMAKE_SOURCE_DIR}/effects/upscale" "${AE_OUT}/effects/upscale"
    COMMAND ${CMAKE_COMMAND} -E copy_directory_if_different "${CMAKE_SOURCE_DIR}/effects/track" "${AE_OUT}/effects/track"
    COMMENT "Assembling build/ae/OnnxFX")
else()
  message(STATUS "After Effects SDK not found at ${AE_SDK_DIR}: skipping the AE plug-in")
endif()
