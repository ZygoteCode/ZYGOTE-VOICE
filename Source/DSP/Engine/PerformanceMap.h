#pragma once

#include "DSP/Engine/Parameters.h"
#include "DSP/Identity/Performance.h"
#include "DSP/Synthesis/DirectSynth.h"

#include <algorithm>
#include <array>

namespace zygote::voice
{
/** The settings that decide how source and target are weighed. Percentages as 0..1. */
struct MapSettings
{
    double similarity = 1.0, timbre = 1.0, stability = 0.2, formant = 0.0;
    double transpose = 0.0, pitchDetail = 1.0, prosody = 1.0, vibrato = 1.0;
    double emotion = 1.0, expression = 1.0, articulation = 0.0, breath = 0.3, registers = 1.0;
    PitchMode pitchMode = PitchMode::MatchVoice;
    bool melodyLock = true, singing = false;
};
[[nodiscard]] MapSettings mapSettings (const ParamSet& p, bool singing) noexcept;

/** Octaves by which the pitch moves as a whole. A song is moved by whole octaves only while the melody is locked: everything else
    would leave the key. current: the octaves at work, which stay unless another octave is clearly better: a voice whose range lies half
    an octave away must not jump up and down while it is still being learnt. */
[[nodiscard]] double transposition (const MapSettings& s, const VoiceNormal& source, const VoiceNormal& target, const double* current = nullptr) noexcept;

/** Splits the pitch into the line (slower than a vibrato), the vibrato and the fine detail, and puts it together again with the
    weights that are wanted. With all weights at one the pitch is untouched, to the last bit of a double. */
class PitchMap
{
public:
    static constexpr int kReach = 15; // frames on both sides that the line looks at: 360 ms, two turns of a vibrato
    /** The settings leave the pitch as it was performed, but for the transposition. */
    [[nodiscard]] static bool untouched (const MapSettings& s, const VoiceNormal& source, const VoiceNormal& target) noexcept;
    void reset() noexcept;
    /** pitches: log2 of the frames t - kReach .. t + ahead, 0 where unvoiced; middle: index of t in it.
        Returns log2 of the pitch that will sound, 0 if unvoiced. */
    [[nodiscard]] static double map (const double* pitches, int middle, int count, const MapSettings& s, const VoiceNormal& source, const VoiceNormal& target, double octaves) noexcept;
};

/** Changes what the core hears of the performance: how much of the effort goes along, and whose register counts. */
void weighPerformance (std::array<float, (std::size_t) kPerformance>& p, double soundingLog, const MapSettings& s, const VoiceNormal& target) noexcept;

/** One frame of the source and the answer of the voice become the target. Causal; every rule is a formula in
    docs/mathematics/performance_map.md and has a test. */
class EnvelopeMap
{
public:
    void reset() noexcept;
    /** answer: envelopes at 0 dB relative to the loudness. sounding: pitch in hertz, 0 = unvoiced. */
    void map (const Envelope& source, double loudness, double top, bool voiced, const std::array<float, (std::size_t) kEnvelope>& answer, float confidence, double sounding, const MapSettings& s, Envelope& out) noexcept;
    /** Mean difference between target and source, dB per band: the colour that the voices differ by. */
    [[nodiscard]] const std::array<float, (std::size_t) kEnvelope>& colour() const noexcept { return mean; }
    /** How much of the way from the source to the voice the harmonics have gone in the last two seconds of voice (0..1). */
    [[nodiscard]] float identity() const noexcept { return whole > 1.0e-6 ? (float) std::clamp (gone / whole, 0.0, 1.0) : 0.0f; }
    /** Distance in dB between the mean colour of what sounds and what the voice answered, over the same time: moves when the timbre
        drifts, and stays when only the words change. */
    [[nodiscard]] float drift() const noexcept;

private:
    using Curve = std::array<float, (std::size_t) kEnvelope>;
    Curve mean {}, slowSource {}, slowTarget {}, held {};
    std::array<float, (std::size_t) kBands> missing {};
    double gone = 0.0, whole = 0.0;
    double level = 0.0;
    int seenVoiced = 0, seenAny = 0;
    bool started = false, wasVoiced = false;
};
} // namespace zygote::voice
