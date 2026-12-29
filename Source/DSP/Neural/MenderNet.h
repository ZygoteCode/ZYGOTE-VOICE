#pragma once

#include "DSP/Neural/CoreNet.h"
#include "DSP/Neural/FrameNet.h"

namespace zygote::voice
{
/** Knows from the analysis of a damaged recording what every band lacks, and how sure that is (ML/zvista/restore.py, Mender;
    docs/machine_learning/restoration.md). Its answer is a correction in decibels, loudness included, and the logarithm of the variance it
    expects its own error to have: a recording that lacks nothing stays as it is. */
class MenderNet : public FrameNet
{
public:
    static constexpr int kSeen = 3 * kBands + 4, kInput = kSeen + 2 * kEnvelope, kOutput = 2 * kEnvelope;
    [[nodiscard]] static std::shared_ptr<const MenderNet> read (const void* data, std::size_t size, std::string& error, bool exact = false);

    /** The level that the envelopes of a frame are seen against: its loudness, but not less than 60 dB below the loud frames. Otherwise silence would
        look like a loud hiss. */
    [[nodiscard]] static double base (double loudness, double top) noexcept;
};

/** What the network is given of every frame: the frame itself, and mean and spread of partials and breath over the last three seconds. A telephone
    or a muffled microphone is known by what is never there. */
class DamagePicture
{
public:
    void reset() noexcept;
    void see (const Envelope& e, const std::array<float, (std::size_t) kBands>& plain, double f0, double voicing, double loudness, double top, float* out) noexcept;

private:
    std::array<float, (std::size_t) kEnvelope> sum {}, square {};
    std::array<float, 2> weight {}; // of partials and breath
};
} // namespace zygote::voice
