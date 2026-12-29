#pragma once

#include "DSP/Synthesis/NoiseShaper.h"
#include "DSP/Synthesis/PartialModel.h"
#include "DSP/Synthesis/PhaseOfGain.h"

#include <cstdint>
#include <vector>

namespace zygote::voice
{
/** What the converted voice should be in one frame. */
struct TargetFrame
{
    double f0 = 0.0, slope = 0.0; // Hz, Hz per second; ignored where the source has no pitch
    Envelope envelope;
};

/** First half of the direct synthesis: takes the source apart into its partials and what is left when they are subtracted (breath,
    consonants, transients). */
class Decomposer
{
public:
    void prepare (double sampleRate) noexcept { fs = sampleRate; }
    void reset() noexcept { tracker.reset(); }
    /** The interval from the previous frame centre to this one. now: partials relative to the centre, turned here to the pitch phase
        of the phrase. path: the way of the phase, kept for the second half. rest: voice without partials. */
    void frame (PartialFrame& now, PhasePath& path, const float* voice, float* rest, int samples) noexcept;

private:
    double fs = 48000.0;
    PhaseTracker tracker;
};

/** White noise of power one, the same for the same samples whatever the blocks of the host. While there is a pitch it swells with every pulse, as
    breath does. */
class Breath
{
public:
    void reset() noexcept { state = 0x9e3779b9u; }
    /** The samples between two frames; path: the way of the pitch phase, voiced: there is a pitch at both ends. */
    void fill (const PhasePath& path, bool voiced, float* out, int samples) noexcept;

private:
    std::uint32_t state = 0x9e3779b9u;
};

/** Second half: partials with the envelope and the pitch of the target, and the rest through the difference of the noise envelopes.

    Both halves keep everything that is particular about the performance: the partials their phases and their small deviations from
    the smooth envelope, the rest its very samples. Only the smooth envelopes are exchanged, and the pitch if it is wanted. If the
    target is the source itself, the output is the input (test "Without a conversion nothing changes").

    What a recording has lost cannot be raised: above a telephone's 3.4 kHz there is nothing. Where the target asks for 24 dB more than there is,
    new sound begins to take over, and from 36 dB on it is alone: partials on the running phase of the voice, with the phases of a throat of
    that shape, and breath. */
class DirectSynth
{
public:
    void prepare (double sampleRate, bool quick = false);
    void reset() noexcept;

    /** Adds the partials of the interval from the frame before to this one. source, before: as the Decomposer left them. */
    void partials (const PartialFrame& before, const PartialFrame& source, const PhasePath& path, const Envelope& sourceEnvelope, const TargetFrame& target, float* out, int samples) noexcept;
    /** 0: what is there is used, 1: it is made anew. gain: dB that the target asks for. */
    [[nodiscard]] static float newShare (float gain) noexcept;
    /** Difference of the noise envelopes, for the shaper. */
    static void gainsFor (const Envelope& source, const Envelope& target, NoiseShaper::Gains& out) noexcept;
    /** The same for new breath (class Breath) in place of what is missing; false: nothing is. */
    [[nodiscard]] bool newBreathFor (const Envelope& source, const Envelope& target, NoiseShaper::Gains& out) const noexcept;
    NoiseShaper shaper;

    /** How much of the fine structure of the source's partials goes along (1 = all). */
    void setTexture (float amount) noexcept { texture = amount; }

private:
    void build (const PartialFrame& source, const Envelope& sourceEnvelope, const TargetFrame& target) noexcept;

    double fs = 48000.0;
    float texture = 1.0f;
    PhaseOfGain phases, throat; // of the change of level, and of the whole target
    PartialFrame now, last;
    bool locked = true; // the target's pitch phase is the source's
};
} // namespace zygote::voice
