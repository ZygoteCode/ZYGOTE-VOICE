# The engine for files: big networks in ONNX Runtime. The library of Microsoft is opened at run time and only when it is needed; without it
# everything else of the plug-in works as before.
# The voice detector of WebRTC (BSD), as Applio uses it: plain C, compiled by itself.
file(GLOB ZYGOTE_VAD_FILES CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/ThirdParty/webrtc_vad/webrtc/common_audio/*/*.c")
add_library(zygote_webrtc_vad STATIC ${ZYGOTE_VAD_FILES} "${PROJECT_SOURCE_DIR}/ThirdParty/webrtc_vad/spl_init.c")
target_include_directories(zygote_webrtc_vad SYSTEM PUBLIC "${PROJECT_SOURCE_DIR}/ThirdParty/webrtc_vad")
target_compile_definitions(zygote_webrtc_vad PRIVATE NDEBUG WEBRTC_WIN)
set_target_properties(zygote_webrtc_vad PROPERTIES FOLDER "ThirdParty")

add_library(zygote_voice_large STATIC LargeEngine.cpp LargeNets.cpp LiveStream.cpp Natural.cpp NaturalLive.cpp Recipe.cpp Runtime.cpp Rvc/Cleanup.cpp Rvc/Rvc.cpp Rvc/RvcEars.cpp Rvc/RvcLive.cpp Rvc/RvcTools.cpp Rvc/RvcVoice.cpp Rvc/Vad.cpp Scribe.cpp Sha256.cpp Signal.cpp Surface.cpp)
target_include_directories(zygote_voice_large PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/..")
target_include_directories(zygote_voice_large SYSTEM PRIVATE "${ZYGOTE_ORT_DIR}/include")
target_link_libraries(zygote_voice_large PUBLIC zygote_voice_dsp zygote_voice_weights PRIVATE dxgi zygote_webrtc_vad)
zygote_apply_compiler_options(zygote_voice_large)
set_target_properties(zygote_voice_large PROPERTIES FOLDER "ZYGOTE")
