# ------------------------------------------------------------------------------
#  Shared plugin code: an INTERFACE library holding the processor, editor, parameter, voice and preset sources, so that the plugin
#  target and the integration tests compile exactly the same code.
# ------------------------------------------------------------------------------
add_library(zvoice_plugin_shared INTERFACE)

# Factory presets are embedded in the binary so the plugin never depends on installed files.
file(GLOB ZYGOTE_FACTORY_PRESET_FILES CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/Presets/factory.json")
if (ZYGOTE_FACTORY_PRESET_FILES)
    juce_add_binary_data(zvoice_factory_presets
        HEADER_NAME ZygoteVoiceFactoryPresets.h
        NAMESPACE ZygoteVoiceFactoryPresets
        SOURCES ${ZYGOTE_FACTORY_PRESET_FILES})
    set_target_properties(zvoice_factory_presets PROPERTIES FOLDER "ZYGOTE")
    target_link_libraries(zvoice_plugin_shared INTERFACE zvoice_factory_presets)
endif()

# The trained networks are part of the binary too (Models/README.md).
file(GLOB ZYGOTE_MODEL_FILES CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/Models/*.zvn")
if (ZYGOTE_MODEL_FILES)
    juce_add_binary_data(zvoice_models
        HEADER_NAME ZygoteVoiceModels.h
        NAMESPACE ZygoteVoiceModels
        SOURCES ${ZYGOTE_MODEL_FILES})
    set_target_properties(zvoice_models PROPERTIES FOLDER "ZYGOTE")
    target_link_libraries(zvoice_plugin_shared INTERFACE zvoice_models)
endif()

# Graphs of the big networks of others, without their weights (docs/architecture/large_engine.md).
file(GLOB ZYGOTE_LARGE_FILES CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/Models/large/*")
juce_add_binary_data(zvoice_large_graphs
    HEADER_NAME ZygoteVoiceLarge.h
    NAMESPACE ZygoteVoiceLarge
    SOURCES ${ZYGOTE_LARGE_FILES})
set_target_properties(zvoice_large_graphs PROPERTIES FOLDER "ZYGOTE")
target_link_libraries(zvoice_plugin_shared INTERFACE zvoice_large_graphs)

target_sources(zvoice_plugin_shared INTERFACE
    "${CMAKE_CURRENT_SOURCE_DIR}/Networks/LargeStore.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/Networks/NetworkStore.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/Parameters/ParameterHelp.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/Parameters/ParameterLayout.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/PluginEditor/PluginEditor.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/PluginProcessor/PluginProcessor.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/Presets/PresetManager.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/UI/Controls.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/UI/Displays.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/UI/Pages.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/UI/PresetBar.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/UI/RvcPage.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/UI/SignalFeed.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/UI/VoiceBrowser.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/UI/ZygoteLookAndFeel.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/Utilities/EditHistory.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/Voices/FileRenderer.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/Voices/LiveNatural.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/Voices/NaturalVoices.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/Voices/SoundFile.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/Voices/SpokenText.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/Voices/VoiceFile.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/Voices/VoiceLibrary.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/Voices/VoiceMaker.cpp"
)

target_include_directories(zvoice_plugin_shared INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}")

target_compile_definitions(zvoice_plugin_shared INTERFACE
    JUCE_WEB_BROWSER=0
    JUCE_USE_CURL=0
    JUCE_USE_MP3AUDIOFORMAT=1
    JUCE_VST3_CAN_REPLACE_VST2=0
    JUCE_MODAL_LOOPS_PERMITTED=0
    ZYGOTE_VERSION_STRING="${PROJECT_VERSION}"
)

target_link_libraries(zvoice_plugin_shared INTERFACE
    zygote_voice_dsp
    zygote_voice_large
    juce::juce_audio_utils
    $<$<PLATFORM_ID:Windows>:mfuuid>
    juce::juce_recommended_config_flags
    juce::juce_recommended_warning_flags
)

# ------------------------------------------------------------------------------
#  Plugin target: VST3 only (no AU, AAX, LV2 or standalone, by specification).
# ------------------------------------------------------------------------------
juce_add_plugin(ZygoteVoice
    COMPANY_NAME                "ZygoteCode"
    BUNDLE_ID                   "com.zygotecode.zygotevoice"
    PLUGIN_MANUFACTURER_CODE    Zygt
    PLUGIN_CODE                 ZgVo
    PRODUCT_NAME                "ZYGOTE VOICE"
    PLUGIN_NAME                 "ZYGOTE VOICE"
    DESCRIPTION                 "Voice conversion that keeps the performance"
    VERSION                     "${PROJECT_VERSION}"
    FORMATS                     VST3
    VST3_CATEGORIES             "Fx" "Pitch Shift"
    IS_SYNTH                    FALSE
    NEEDS_MIDI_INPUT            FALSE
    NEEDS_MIDI_OUTPUT           FALSE
    IS_MIDI_EFFECT              FALSE
    EDITOR_WANTS_KEYBOARD_FOCUS FALSE
    COPY_PLUGIN_AFTER_BUILD     ${ZYGOTE_COPY_PLUGIN}
    VST3_AUTO_MANIFEST          TRUE
)
target_link_libraries(ZygoteVoice PRIVATE zvoice_plugin_shared)
set_target_properties(ZygoteVoice PROPERTIES FOLDER "ZYGOTE")
# ONNX Runtime (MIT) travels beside the plug-in and is opened only when a file is converted with the big networks. DirectML is part of Windows.
add_custom_command(TARGET ZygoteVoice_VST3 POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${ZYGOTE_ORT_DIR}/onnxruntime.dll" "$<TARGET_FILE_DIR:ZygoteVoice_VST3>/onnxruntime.dll"
    COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:ZygoteVoice_VST3>/../Resources/Licences"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${ZYGOTE_ORT_DIR}/LICENSE" "$<TARGET_FILE_DIR:ZygoteVoice_VST3>/../Resources/Licences/ONNX Runtime.txt"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${ZYGOTE_ORT_DIR}/ThirdPartyNotices.txt" "$<TARGET_FILE_DIR:ZygoteVoice_VST3>/../Resources/Licences/ONNX Runtime, third parties.txt"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${PROJECT_SOURCE_DIR}/ThirdParty/webrtc_vad/LICENSE" "$<TARGET_FILE_DIR:ZygoteVoice_VST3>/../Resources/Licences/WebRTC voice detector.txt"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${PROJECT_SOURCE_DIR}/ThirdParty/swift_f0/LICENSE" "$<TARGET_FILE_DIR:ZygoteVoice_VST3>/../Resources/Licences/SwiftF0.txt")
