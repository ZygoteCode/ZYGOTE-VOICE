# Weights that others have published, opened as numbers only. No framework, nothing executed.
add_library(zygote_voice_weights STATIC TensorFile.cpp)
target_include_directories(zygote_voice_weights PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/..")
zygote_apply_compiler_options(zygote_voice_weights)
set_target_properties(zygote_voice_weights PROPERTIES FOLDER "ZYGOTE")
