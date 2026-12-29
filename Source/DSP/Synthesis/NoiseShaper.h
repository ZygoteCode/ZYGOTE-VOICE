#pragma once

#include "DSP/Core/Stft.h"
#include "DSP/Representation/Bands.h"

#include <array>
#include <vector>

namespace zygote::voice
{
/** Passes a signal through a filter that follows gains on the band axis (zero phase, overlap-add of windows of 21 ms every quarter of
    that). With all gains at 0 dB the output is the input: the windows add up to one. The caller holds the signals and calls
    window() once per hop; the gains belong to the middle of the window. */
class NoiseShaper
{
public:
    using Gains = std::array<float, (std::size_t) kBands>; // dB

    /** quick: half the window, half the delay; the filter is only half as sharp. */
    void prepare (double sampleRate, bool quick = false);
    [[nodiscard]] int size() const noexcept { return length; }
    [[nodiscard]] int hop() const noexcept { return length / 4; }

    /** in: size() samples; out: size() samples, added to. */
    void window (const float* in, const Gains& gains, float* out) noexcept;

private:
    int length = 1024;
    std::vector<float> analysis, synthesis, buffer, re, im;
    std::vector<int> lower;
    std::vector<float> upper;
    RealFft fft;
};
} // namespace zygote::voice
