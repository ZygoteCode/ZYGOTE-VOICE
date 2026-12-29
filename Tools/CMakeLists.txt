# zvoice_lab: analysis and rendering from the command line, the same code as the plug-in.
add_executable(zvoice_lab Lab/Main.cpp RenderTool/WavFile.cpp)
target_include_directories(zvoice_lab PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(zvoice_lab PRIVATE zygote_voice_dsp zygote_voice_large)
target_compile_definitions(zvoice_lab PRIVATE ZYGOTE_ORT_LIBRARY="${ZYGOTE_ORT_DIR}/onnxruntime.dll")
zygote_apply_compiler_options(zvoice_lab)
set_target_properties(zvoice_lab PROPERTIES FOLDER "ZYGOTE")

# Pictures of the editor without a window (documentation, review).
if (ZYGOTE_BUILD_PLUGIN)
    add_executable(zvoice_ui_snapshot UISnapshot/Main.cpp RenderTool/WavFile.cpp)
    target_include_directories(zvoice_ui_snapshot PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(zvoice_ui_snapshot PRIVATE zvoice_plugin_shared)
    target_compile_definitions(zvoice_ui_snapshot PRIVATE ZYGOTE_ORT_LIBRARY="${ZYGOTE_ORT_DIR}/onnxruntime.dll")
    set_target_properties(zvoice_ui_snapshot PROPERTIES FOLDER "ZYGOTE")
endif()

# Minimal offline VST3 host: loads the bundle that was built (or any other plug-in) through the VST3 interface, as a DAW does.
if (ZYGOTE_BUILD_PLUGIN)
    add_executable(zvoice_bench_host BenchHost/Main.cpp RenderTool/WavFile.cpp)
    target_include_directories(zvoice_bench_host PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    target_include_directories(zvoice_bench_host SYSTEM PRIVATE
        "${PROJECT_SOURCE_DIR}/External/JUCE/modules/juce_audio_processors_headless/format_types/VST3_SDK")
    target_compile_definitions(zvoice_bench_host PRIVATE
        JUCE_PLUGINHOST_VST3=1 JUCE_WEB_BROWSER=0 JUCE_USE_CURL=0 JUCE_MODAL_LOOPS_PERMITTED=1)
    target_link_libraries(zvoice_bench_host PRIVATE
        juce::juce_audio_processors juce::juce_recommended_config_flags)
    set_target_properties(zvoice_bench_host PROPERTIES FOLDER "ZYGOTE")
endif()
