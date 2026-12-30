# ==============================================================================
#  ZYGOTE VOICE - voice conversion that keeps the performance (architecture Z-VISTA)
#  Root build script.
#
#  Targets
#    zygote_voice_dsp       JUCE-independent C++20 library: analysis, identity, conversion, synthesis, inference
#    ZygoteVoice            JUCE plugin (VST3 only) built on top of zygote_voice_dsp
#    zygote_voice_weights   reads weights that others have published, as numbers only
#    zygote_voice_large     the big networks of the engine for files, in ONNX Runtime
#    zvoice_lab             command-line analysis and rendering: the training lab and the validation harness use the same code
#                           as the plugin
#    zvoice_ui_snapshot     renders the editor off-screen to a PNG (layout review without a host)
#    zvoice_tests           Catch2 DSP tests;  zvoice_plugin_tests  plugin integration tests
# ==============================================================================
cmake_minimum_required(VERSION 3.25)

project(ZygoteVoice
    VERSION 0.2.0
    DESCRIPTION "ZYGOTE VOICE - voice conversion that keeps the performance"
    LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set_property(GLOBAL PROPERTY USE_FOLDERS ON)

if (MSVC)
    # Static runtime: the VST3 does not depend on the VC++ redistributable being installed.
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()

option(ZYGOTE_BUILD_PLUGIN "Build the JUCE VST3 plugin" ON)
option(ZYGOTE_BUILD_TESTS  "Build the automated tests" ON)
option(ZYGOTE_BUILD_TOOLS  "Build the command-line tools" ON)
option(ZYGOTE_COPY_PLUGIN  "Copy the VST3 into the system VST3 folder after building (needs admin rights)" OFF)

set(ZYGOTE_JUCE_DIR   "${CMAKE_CURRENT_SOURCE_DIR}/External/JUCE"   CACHE PATH "JUCE source directory")
set(ZYGOTE_CATCH2_DIR "${CMAKE_CURRENT_SOURCE_DIR}/External/Catch2" CACHE PATH "Catch2 source directory")
set(ZYGOTE_ORT_DIR    "${CMAKE_CURRENT_SOURCE_DIR}/External/onnxruntime" CACHE PATH "ONNX Runtime: headers and library")

include(cmake/ZygoteCompilerOptions.cmake)

add_subdirectory(Source/DSP)
add_subdirectory(Source/Weights)
if (NOT EXISTS "${ZYGOTE_ORT_DIR}/include/onnxruntime_c_api.h")
    message(FATAL_ERROR "ONNX Runtime not found in ${ZYGOTE_ORT_DIR}. Run scripts/fetch_dependencies.ps1 first.")
endif()
add_subdirectory(Source/Large)

if (ZYGOTE_BUILD_PLUGIN)
    if (NOT EXISTS "${ZYGOTE_JUCE_DIR}/CMakeLists.txt")
        message(FATAL_ERROR "JUCE not found in ${ZYGOTE_JUCE_DIR}. Run scripts/fetch_dependencies.ps1 first.")
    endif()
    add_subdirectory("${ZYGOTE_JUCE_DIR}" "${CMAKE_BINARY_DIR}/External/JUCE")
    add_subdirectory(Source)
endif()

if (ZYGOTE_BUILD_TOOLS)
    add_subdirectory(Tools)
endif()

if (ZYGOTE_BUILD_TESTS)
    if (NOT EXISTS "${ZYGOTE_CATCH2_DIR}/CMakeLists.txt")
        message(FATAL_ERROR "Catch2 not found in ${ZYGOTE_CATCH2_DIR}. Run scripts/fetch_dependencies.ps1 first.")
    endif()
    enable_testing()
    add_subdirectory("${ZYGOTE_CATCH2_DIR}" "${CMAKE_BINARY_DIR}/External/Catch2" EXCLUDE_FROM_ALL)
    list(APPEND CMAKE_MODULE_PATH "${ZYGOTE_CATCH2_DIR}/extras")
    add_subdirectory(Tests)
endif()
