# JUCE-independent library: every algorithm of the plug-in lives here, so it can be tested, rendered offline and used by the
# training lab without the plug-in framework.
add_library(zygote_voice_dsp STATIC
    Analysis/VoiceTrack.cpp
    Core/Kernels.cpp
    Core/KernelsAvx2.cpp
    Engine/Conversion.cpp
    Engine/OfflineRender.cpp
    Engine/Parameters.cpp
    Engine/PerformanceMap.cpp
    Engine/Pipeline.cpp
    Engine/Restorer.cpp
    Engine/SourceProfile.cpp
    Engine/VoiceEngine.cpp
    Identity/Performance.cpp
    Identity/VoiceModel.cpp
    Neural/CoreNet.cpp
    Neural/Layers.cpp
    Neural/FrameNet.cpp
    Neural/ListenerNet.cpp
    Neural/MenderNet.cpp
    Representation/PlainSpectrum.cpp
    Representation/RepAnalyzer.cpp
    Synthesis/DirectSynth.cpp
    Synthesis/NoiseShaper.cpp
    Synthesis/PartialModel.cpp
    # Pitch tracker of ZYGOTE TUNE (same author and licence), see Pitch/README.md
    Pitch/Core/Fft.cpp
    Pitch/Core/RealFft.cpp
    Pitch/Core/SimdKernels.cpp
    Pitch/PitchDetection/PitchAnalyzer.cpp
    Pitch/PitchDetection/PolyphonyAnalyzer.cpp
)
target_include_directories(zygote_voice_dsp PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/..")
zygote_apply_compiler_options(zygote_voice_dsp)
# One file is compiled for AVX2; it runs only on processors that have it (checked at start-up). Everything else needs SSE2.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "AMD64|x86_64")
    set_source_files_properties(Core/KernelsAvx2.cpp PROPERTIES COMPILE_OPTIONS "$<IF:$<CXX_COMPILER_ID:MSVC>,/arch:AVX2,-mavx2;-mfma>")
    set_source_files_properties(Core/Kernels.cpp PROPERTIES COMPILE_DEFINITIONS ZYGOTE_HAS_AVX2=1)
else()
    set_source_files_properties(Core/KernelsAvx2.cpp PROPERTIES HEADER_FILE_ONLY TRUE)
endif()
set_target_properties(zygote_voice_dsp PROPERTIES FOLDER "ZYGOTE")
