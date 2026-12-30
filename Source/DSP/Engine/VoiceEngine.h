#pragma once

#include "DSP/Core/Buffers.h"
#include "DSP/Engine/Pipeline.h"

#include <atomic>

namespace zygote::voice
{
/** One voice fitted to the networks of every quality. */
struct VoiceSet
{
    std::array<std::shared_ptr<const VoiceModel>, (std::size_t) kNumQualities> model;
};

/** The whole signal path: input gain, conversion in the chosen quality, two lanes, monitoring, dry / wet, level match and click-free
    bypass. Audio thread: process(). Everything else belongs to one other thread, except where it says otherwise. */
class VoiceEngine
{
public:
    enum Slot
    {
        TargetA = 0,
        TargetB,
        Second,
        kSlots
    };

    /** Allocates all qualities. Before process(), or while it is not running. */
    void prepare (double sampleRate, int maxBlock, const std::array<QualitySetup, (std::size_t) kNumQualities>& setups);
    void reset() noexcept;

    /** Takes a voice for a slot (null = none). The one before is freed when the audio thread no longer looks at it. Any time. */
    void setVoice (Slot slot, std::shared_ptr<const VoiceSet> voice);
    /** Call now and then (timer): frees what is no longer used, and prepares the qualities that are not at work for their next use. */
    void collect();
    /** What is normal for the source, from the session; nullptr: learnt while listening. */
    void setProfile (const KnownSource* profile);

    void setParameters (const ParamSet& p) noexcept { parameters = p; }
    /** In place, 1 or 2 channels. The voice is the sum of both. */
    void process (float* const* io, int channels, int n) noexcept;

    /** Latency of what is at work, in samples. Changes behind a crossfade when the quality is changed or the restoration is switched. */
    [[nodiscard]] int latency() const noexcept { return shownLatency.load (std::memory_order_relaxed); }
    [[nodiscard]] int latencyOf (Quality q, bool restoring = false) const noexcept { return pipelines[(std::size_t) q + (restoring ? (std::size_t) kNumQualities : 0)].latency(); }
    [[nodiscard]] double sampleRate() const noexcept { return fs; }

    struct Telemetry
    {
        Pipeline::State frame;
        float inputDb = -120.0f, outputDb = -120.0f, inputPeak = 0.0f, outputPeak = 0.0f;
        int latency = 0, quality = 0;
        bool voice = false; // a voice is loaded and the networks are there
        bool restoring = false;
        std::int64_t time = 0;
    };
    [[nodiscard]] const Telemetry& telemetry() const noexcept { return shown; }

    /** For files in two passes (Large/LargeEngine.h). The first pass keeps what every frame should become and how the lanes sound; in the second one
        finished sounds take the place of the synthesis, and everything after it (levels, places, mix) is as always. Set before process();
        never on the audio thread of a host: it takes memory. */
    struct Offline
    {
        const std::vector<PitchHint>* hints = nullptr;
        std::array<std::vector<TargetFrame>, (std::size_t) Pipeline::kLanes>* targets = nullptr;
        std::array<std::vector<std::array<float, (std::size_t) kSurface>>, (std::size_t) Pipeline::kLanes>* surfaces = nullptr;
        std::array<std::vector<float>, (std::size_t) Pipeline::kLanes>* heard = nullptr; // sample for sample with the input
        std::array<const std::vector<float>*, (std::size_t) Pipeline::kLanes> sound {};  // the same, to be used instead
        bool rests = false; // and nobody asks what the engine itself would have said: it need not work
    } offline;

private:
    void chunk (float* const* io, int channels, int n) noexcept;
    void readVoices() noexcept;

    double fs = 48000.0;
    int maximum = 0, active = 1, coming = -1, warm = 0;
    ParamSet parameters;
    static constexpr int kPaths = 2 * kNumQualities; // the qualities, and once more with the restoration in front
    [[nodiscard]] int wantedPath() const noexcept;
    std::vector<Pipeline> pipelines = std::vector<Pipeline> ((std::size_t) kPaths); // large: not inside the object, which a host may put anywhere
    /** Emptying a pipeline takes a millisecond: too long for the audio thread, so collect() does it for those that wait. */
    enum Condition
    {
        Used = 0,
        Cleaning,
        Clean,
        AtWork
    };
    std::array<std::atomic<int>, (std::size_t) kPaths> condition {};
    std::atomic<int> shownLatency { 0 };

    // Voices: the owner writes a pointer and a new number; the audio thread copies both and says which number it has seen.
    struct Shelf
    {
        std::shared_ptr<const VoiceSet> owned;
        std::atomic<const VoiceSet*> wanted { nullptr };
        const VoiceSet* used = nullptr;
    };
    std::array<Shelf, (std::size_t) kSlots> shelves;
    std::atomic<std::uint64_t> offered { 1 }, seen { 0 };
    std::vector<std::pair<std::uint64_t, std::shared_ptr<const VoiceSet>>> retired;
    std::array<KnownSource, 8> profiles {}; // the newest is written where nobody has looked for a long time
    std::atomic<int> profileAt { -1 };

    std::vector<float> mono, work;
    std::array<std::vector<float>, 2 * Pipeline::kLanes> now, old; // partials and rest of both lanes
    std::array<std::vector<float>, 2> wet;
    std::array<SampleDelay, 2> dry, dryNext; // the original, as late as the quality at work and as the one that is coming
    FadedDelay later;                        // delay of the second lane
    std::vector<float> dryOut[2], dryFade, gains;
    Smoothed inputGain, outputGain, mix, laneLevel, laneLeft, laneRight, bypass, match;
    double wetPower = 0.0, dryPower = 0.0;
    int fadeAt = 0, fadeLength = 1; // change of quality: a raised cosine
    [[nodiscard]] float fadeGain (int samplesLater) const noexcept;
    std::int64_t position = 0; // samples since reset()
    int clock = 0; // the loudness match looks at its powers every 64 samples, wherever the blocks of the host begin
    Telemetry shown;
};
} // namespace zygote::voice
