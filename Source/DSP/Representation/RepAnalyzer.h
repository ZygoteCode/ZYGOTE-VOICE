#pragma once

#include "DSP/Core/Fft.h"
#include "DSP/Representation/Bands.h"
#include "DSP/Representation/Partials.h"

#include <memory>
#include <vector>

namespace zygote::voice
{
/** Pitch-synchronous analysis (docs/mathematics/representation.md).

    The segment around the frame centre is warped to a constant pitch and resampled so that an even number P of periods fills the
    transform exactly. A Hann window then spreads every partial over three bins, and the bins from P k + 2 to P k + P - 2 hold
    nothing but noise. The split between harmonics and noise needs no threshold and survives vibrato and glides.

    prepare() allocates, analyse() does not. */
class RepAnalyzer
{
public:
    /** 32 to 192 kHz. Nothing above 21 kHz is analysed. */
    void prepare (double sampleRate);
    [[nodiscard]] double sampleRate() const noexcept { return fs; }

    /** Samples needed on each side of the centre. */
    [[nodiscard]] int reach (double f0) const noexcept;
    [[nodiscard]] int longestReach() const noexcept { return reach (kLowestF0); }
    static constexpr double kLowestF0 = 50.0, kHighestF0 = 1200.0;

    /** centre: sample at the middle of the frame, with reach (f0) samples readable on both sides. f0 = 0: unvoiced.
        slope, curve: first and second derivative of log2 of the pitch (octaves per second, per second squared). In a frame of
        a bass a vibrato runs through a third of its cycle: a straight line would not follow it.
        partials: complex amplitudes relative to the centre, from a shorter window (two periods, at least 12 ms) that still
        keeps the partials apart: its zeros fall on the neighbours. Time and phase are left to the caller.
        available: samples after the centre that exist, if they are fewer than reach (f0): a falling pitch, whose frame lasts longer,
        is then taken for a straighter one. At least shortReach (f0). */
    void analyse (const float* centre, double f0, double slope, double curve, Envelope& out, PartialFrame* partials = nullptr, int available = 0) noexcept;
    /** Samples needed after the centre when the pitch stands still. */
    [[nodiscard]] int shortReach (double f0) const noexcept;
    /** Power per hertz on the band axis from a fixed frame of 21 to 23 ms, whatever the pitch: what a recogniser wants to see. */
    void plain (const float* centre, std::array<float, (std::size_t) kBands>& out) noexcept;
    /** Half of the frame in seconds. */
    [[nodiscard]] static double halfFrame (double f0) noexcept { return 0.5 * periodsFor (f0) / f0; }

private:
    static constexpr int kPhases = 256;
    int taps = 16; // of the interpolation; more above 50 kHz, where it also keeps out what would fold back
    int plainSize = 1024; // 21 to 23 ms
    [[nodiscard]] static int periodsFor (double f0) noexcept;
    [[nodiscard]] static int shortPeriodsFor (double f0) noexcept;
    [[nodiscard]] int samplesPerPeriod (double f0) const noexcept;
    [[nodiscard]] RealFft& transform (int size) noexcept;

    double fs = 48000.0;
    std::vector<std::unique_ptr<RealFft>> ffts; // every size that can occur, made by prepare()
    std::vector<float> sinc;                    // (kPhases + 1) x taps
    std::vector<float> warped, segment, re, im, power, window;
    std::vector<double> cumulative, partialDb, noiseDb;
};

/** Power of a voice as it is heard: harmonics and noise through the K weighting of BS.1770, in dB. */
[[nodiscard]] float loudnessOf (const Envelope& e, double f0) noexcept;
} // namespace zygote::voice
