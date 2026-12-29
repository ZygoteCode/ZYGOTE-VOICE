#pragma once

#include "DSP/Neural/CoreNet.h"
#include "DSP/Synthesis/DirectSynth.h"
#include "Large/LargeNets.h"

namespace zygote::large
{
/** What a lane of the light engine has worked out for a file (VoiceEngine::Offline): what every frame should become, and how it sounds with the
    partials and the breath of the performer. */
struct Lane
{
    const std::vector<voice::TargetFrame>* targets = nullptr;
    const std::vector<float>* heard = nullptr;
    const std::vector<std::array<float, (std::size_t) voice::kSurface>>* surface = nullptr; // what the voice shows beyond its envelopes (Surface.h)
};

/** A sound made from nothing but pitch and envelopes: pulses on a running phase through the throat of the target, and breath. 44.1 kHz, 512
    samples a frame. */
[[nodiscard]] std::vector<float> soundFrom (const std::vector<voice::TargetFrame>& targets);

/** The voice of a lane made anew by BigVGAN: nothing of the performer's waveform is left. It reads the spectrogram of soundFrom(); texture mixes in
    that of the light engine, decibel by decibel, so that the grain of the performance comes back without two waveforms ever being added.
    out: as long as the file, at its rate. */
[[nodiscard]] bool renew (LargeNets& nets, const Lane& lane, double texture, double sampleRate, std::size_t length, std::vector<float>& out, const Progress& progress, std::string& error);
} // namespace zygote::large
