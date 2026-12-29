#pragma once

#include "DSP/Engine/Restorer.h"
#include "DSP/Identity/Performance.h"

#include <algorithm>
#include <array>

namespace zygote::voice
{
/** Learns while it listens what is normal for the voice that comes in: quantiles from histograms that forget slowly. A profile that
    was saved with the session takes its place, so that a song sounds the same every time it is played. */
class SourceProfile
{
public:
    void reset() noexcept;
    /** One frame. Cheap; the quantiles are read again every eighth voiced frame. */
    void add (double f0, double loudness, const FrameStyle& style) noexcept;
    [[nodiscard]] const VoiceNormal& normal() const noexcept { return value; }
    /** Seconds of voice it rests on. */
    [[nodiscard]] double seconds() const noexcept { return voiced * kFrameSeconds; }

private:
    static constexpr int kLevels = 120, kPitches = 120; // 1 dB from -110 dB; 1/24 octave from 45 Hz
    std::array<float, (std::size_t) kLevels> levels {};
    std::array<float, (std::size_t) kPitches> pitches {};
    VoiceNormal value;
    double clear = 0.0, clear2 = 0.0, tilt = 0.0, tilt2 = 0.0, weight = 0.0;
    double voiced = 0.0;
    int count = 0;
};

/** What a session knows about the voice that comes in. */
struct KnownSource
{
    VoiceNormal normal;
    bool singing = false;
    bool restored = false; // learnt behind the restoration
    HeardColour colour;    // then only: what the enhancement compares with a studio
};

/** A song or speech? Running shares of simple facts about the pitch (does it hold still, for how long is there voice without a break, how
    fast does it move), weighed by a logistic regression that was fitted on songs and exercises against five collections of readers
    (ML/tests/e36_material_fit.py, docs/validation/results.md). Two answers: it is a song, and somebody certainly speaks. Between them
    lies doubt, and in doubt the key is kept: a song in another key is ruined, a sentence that begins half an octave away from the
    register of the target is not. */
class MaterialObserver
{
public:
    /** known: an earlier session has told; that weighs as much as two seconds of voice. */
    void reset (bool known = false, bool startsSinging = false) noexcept;
    void add (double f0) noexcept;
    [[nodiscard]] bool singing() const noexcept { return song; }
    [[nodiscard]] bool speaking() const noexcept { return talk; }
    /** Above 0: rather a song. */
    [[nodiscard]] double score() const noexcept { return value; }
    /** Share of the voice that holds a note: the middle of the last 280 ms stays within 60 cents, whatever a vibrato does around it. */
    [[nodiscard]] double heldShare() const noexcept { return sums[0] / std::max (weight, 1.0e-9); }

private:
    static constexpr int kMemory = 24, kFacts = 5;
    std::array<double, (std::size_t) kMemory> past {};
    std::array<double, (std::size_t) kFacts> sums {};
    double weight = 0.0, active = 0.0, activeWeight = 0.0; // plain means at first, then they forget with 2.5 s
    double value = 0.0, before = 0.0, trust = 0.5, seconds = 0.0;
    int run = 0, gap = 1 << 20, at = 0;
    bool song = false, talk = false;
};

/** Everything about the source at once, from a whole recording. False when there is hardly any voice in it. */
[[nodiscard]] bool knowSource (const Track& track, KnownSource& out);
} // namespace zygote::voice
