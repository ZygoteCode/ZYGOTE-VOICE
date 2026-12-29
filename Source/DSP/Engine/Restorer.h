#pragma once

#include "DSP/Neural/MenderNet.h"

namespace zygote::voice
{
/** What the user wants of the restoration. Percentages as 0..1. */
struct MendSettings
{
    bool on = false;
    double amount = 0.5;  // 0: the recording as it is; 0.5: what the voice most likely was; 1: as alive as real voices are
    double lost = 1.0;    // level of what is made anew where the recording has nothing
    double enhance = 0.0; // towards the sound of a studio, without a network
};

/** Partials, breath and consonants of a well recorded voice on average, in dB relative to its loudness, and by how much good recordings of different people
    differ from that (ML/zvista/studio.py). */
struct StudioColour
{
    std::array<std::array<float, (std::size_t) kBands>, 3> mean, spread, most; // most: 95 % of the frames stay below mean + most
};
[[nodiscard]] StudioColour studioColour (double logPitch, bool singing) noexcept;

/** The mean envelopes of vowels (partials) and consonants (noise) of one recording, dB relative to the loudness, and how many frames each rests on. */
struct HeardColour
{
    std::array<std::array<float, (std::size_t) kBands>, 2> mean {};
    std::array<float, 2> weight {};
    [[nodiscard]] bool known() const noexcept { return weight[0] > 0.0f || weight[1] > 0.0f; }
};

/** Turns the envelopes of a damaged recording into those that the voice had. Everything here is a formula (docs/machine_learning/restoration.md): the
    network says what is missing and how sure it is, and the settings say how far to believe it. Causal, no latency, nothing allocates. */
class Restorer
{
public:
    void reset() noexcept;
    struct Frame
    {
        double f0 = 0.0, loudness = -120.0, top = -20.0; // as analysed
        double logPitch = 7.6;                           // of the voice as a whole
        bool singing = false;
        const HeardColour* colour = nullptr;             // of the whole recording, if it is known already: the enhancement then stands still
    };
    /** change, doubt: the answer of a MenderNet for this frame, kEnvelope numbers each; null: there is none, and only the enhancement works.
        out: levels as they come out; the loud frames together stay as loud as they were. */
    void mend (const Envelope& came, const Frame& frame, const float* change, const float* doubt, const MendSettings& s, Envelope& out) noexcept;
    /** dB that every band is moved by on average in the last seconds (partials, breath), for displays. */
    [[nodiscard]] const std::array<float, (std::size_t) kEnvelope>& correction() const noexcept { return shown; }
    /** What has been heard of the recording so far, behind the network and before the enhancement. */
    [[nodiscard]] const HeardColour& heard() const noexcept { return colour; }
    /** The highest frequency that the recording has something at, in Hz, as far as it is known by now. */
    [[nodiscard]] double edge() const noexcept;

private:
    using Curve = std::array<float, (std::size_t) kEnvelope>;
    using Bands = std::array<float, (std::size_t) kBands>;
    /** Means over the last seconds that begin as plain means. */
    struct Memory
    {
        float weight = 0.0f;
        [[nodiscard]] float take (float w, float keep) noexcept // share of what comes in now
        {
            weight = keep * weight + w;
            return weight > 1.0e-6f ? w / weight : 0.0f;
        }
    };
    void enhance (const Frame& f, float heard, double amount, Curve& y) noexcept;

    Curve shown {}, middle {}, square {};
    Curve asked {}, swing {}, wrong {}; // of the network's answer over the last seconds: mean, variance around it, variance that it expects of its own error
    std::array<Memory, 2> alive {}, seen {}, pictured {}, proven {};
    HeardColour colour {};
    Bands curve {}, over {}, there {};
    float level = 0.0f, lift = 0.0f;
    Memory levels, lifts;
    double knownPitch = -1.0;
    bool knownSinging = false;
    StudioColour studio {};
};
} // namespace zygote::voice
