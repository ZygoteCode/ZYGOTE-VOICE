include(Catch)

# DSP tests of the JUCE-independent library.
add_executable(zvoice_tests
    Support/AllocationCounter.cpp
    Unit/EngineTests.cpp
    Unit/LargeTests.cpp Unit/LiveTests.cpp
    Unit/NaturalLiveTests.cpp Unit/NaturalTests.cpp
    Unit/MendingTests.cpp
    Unit/ReviewTests.cpp
    Unit/PipelineTests.cpp
    Unit/RepresentationTests.cpp
    Unit/RestoreTests.cpp
    Unit/RvcTests.cpp
    Unit/ScribeTests.cpp
    Unit/SynthesisTests.cpp
    Unit/WeightTests.cpp
)
target_include_directories(zvoice_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(zvoice_tests PRIVATE zygote_voice_dsp zygote_voice_large Catch2::Catch2WithMain)
target_compile_definitions(zvoice_tests PRIVATE ZYGOTE_ORT_LIBRARY="${ZYGOTE_ORT_DIR}/onnxruntime.dll")
zygote_apply_compiler_options(zvoice_tests)
set_target_properties(zvoice_tests PROPERTIES FOLDER "ZYGOTE/Tests")
catch_discover_tests(zvoice_tests DISCOVERY_MODE PRE_TEST)

# Plug-in integration tests: processor, parameters, state, voices, files, editor (JUCE side).
if (ZYGOTE_BUILD_PLUGIN)
    add_executable(zvoice_plugin_tests Integration/PluginTests.cpp)
    target_include_directories(zvoice_plugin_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(zvoice_plugin_tests PRIVATE zvoice_plugin_shared Catch2::Catch2)
    target_compile_definitions(zvoice_plugin_tests PRIVATE ZYGOTE_ORT_LIBRARY="${ZYGOTE_ORT_DIR}/onnxruntime.dll")
    set_target_properties(zvoice_plugin_tests PROPERTIES FOLDER "ZYGOTE/Tests")
    catch_discover_tests(zvoice_plugin_tests DISCOVERY_MODE PRE_TEST)
endif()
