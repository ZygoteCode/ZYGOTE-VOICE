# The engine for files: big networks in ONNX Runtime. The library of Microsoft is opened at run time and only when it is needed; without it
# everything else of the plug-in works as before.
add_library(zygote_voice_large STATIC LargeEngine.cpp LargeNets.cpp LiveStream.cpp Natural.cpp NaturalLive.cpp Recipe.cpp Runtime.cpp Rvc.cpp Scribe.cpp Sha256.cpp Signal.cpp Surface.cpp)
target_include_directories(zygote_voice_large PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/..")
target_include_directories(zygote_voice_large SYSTEM PRIVATE "${ZYGOTE_ORT_DIR}/include")
target_link_libraries(zygote_voice_large PUBLIC zygote_voice_dsp zygote_voice_weights PRIVATE dxgi)
zygote_apply_compiler_options(zygote_voice_large)
set_target_properties(zygote_voice_large PROPERTIES FOLDER "ZYGOTE")
