#pragma once

#include "DSP/Neural/Layers.h"
#include "DSP/Representation/Bands.h"

#include <array>
#include <memory>

namespace zygote::voice
{
inline constexpr int kContent = 256, kPerformance = 8, kEnvelope = 2 * kBands;

/** Groups of band cosines, from coarse colours to the finest grain: each has a trust of its own in what a reference says (net.FINENESS). */
inline constexpr std::array<int, 4> kFineness { 0, 8, 24, kBands };
inline constexpr int kLongestFilter = 16; // frames that the transport in time may look at
inline constexpr int kSurface = 128;      // bands of the spectrogram that the engine for files reads
inline constexpr int kFinenesses = (int) kFineness.size() - 1;

/** Orthonormal cosines over the bands, one in every row, the coarsest first; and the same table turned, for the way back. */
struct BandCosines
{
    BandCosines() noexcept;
    std::array<float, (std::size_t) (kBands * kBands)> there, back;
};
[[nodiscard]] const BandCosines& bandCosines() noexcept;

/** What the core hears in one frame. */
struct CoreInput
{
    std::array<float, (std::size_t) kContent> content {};
    std::array<float, (std::size_t) kPerformance> performance {};
};

/** The core network of Z-VISTA (ML/zvista/net.py): content and performance to features, and from them, through the operator of a
    voice, to envelopes. Weights only: shared by all streams, never changed. */
class CoreNet
{
public:
    /** Null with a message when the file does not fit. The frames stored in the file are worked out again first. */
    /** exact: see ListenerNet. */
    [[nodiscard]] static std::shared_ptr<const CoreNet> read (const void* data, std::size_t size, std::string& error, bool exact = false);

    int width = 0, featureCount = 0, voiceWidth = 0, lookahead = 0;
    Dense content, performanceIn, performanceOut, features, base;
    std::vector<TimeBlock> blocks;
    std::vector<float> gain;               // of the last normalisation
    std::array<std::array<std::vector<float>, (std::size_t) kFinenesses>, 2> hold; // precision of the prior for partials and breath, features + 1 each

    /** What stands between the answers of this network, which are means, and what voices really do; measured on voices it has not learnt from
        (ML/zvista/voice.py, docs/mathematics/transport.md). Without it the voices keep the calm of a mean. */
    struct Finish
    {
        std::array<std::vector<float>, 2> bands; // [80][80]: optimal transport over the bands, partials and breath
        std::array<std::vector<float>, 2> time;  // [80][taps]: the transport in time, a filter for every cosine; tap 0 is the frame itself
        int taps = 0;
        float amount = 0.0f, reach = 1.0f; // of the memory: how much of what was left over comes back, how near a sound has to be
        /** [features + 1][128]: what the spectrogram of a voice shows beyond the sound made from its envelopes, on average over many voices
            (ML/zvista/surface.py). For the engine for files; empty: that engine shows the envelopes and nothing else. */
        std::vector<float> surface;
    } finish;
    // the encoder of the voice vector
    Dense enter, look, leave;
    std::vector<TimeBlock> identityBlocks;
    std::string description;

    [[nodiscard]] Steering steer (const float* voice) const;
    /** Vector of a voice from its frames: envelope relative to the loudness (160), performance, content; mask 0 or 1. */
    [[nodiscard]] std::vector<float> identify (const std::vector<std::array<float, (std::size_t) kEnvelope>>& envelope, const std::vector<CoreInput>& input) const;
};

/** One stream through the core: a frame in, the features of the frame `lookahead` earlier out. Beyond both ends of a phrase every layer
    sees zeros, as in training. */
class CoreStream
{
public:
    void prepare (std::shared_ptr<const CoreNet> net);
    void reset() noexcept;
    /** in = null: the phrase is over; `lookahead` more calls bring the last frames. Returns the number of the frame the features
        belong to; negative: not there yet. */
    int push (const CoreInput* in, const Steering& s, float* features) noexcept;
    /** The same in pieces: begin, step for every block, finish. */
    void begin (const CoreInput* in) noexcept;
    void step (const Steering& s, int block) noexcept { stack.step (core->blocks, &s, x.data(), block); }
    int finish (float* features) noexcept;
    [[nodiscard]] const CoreNet* net() const noexcept { return core.get(); }

private:
    std::shared_ptr<const CoreNet> core;
    BlockStack stack;
    std::vector<float> x, side;
};
} // namespace zygote::voice
