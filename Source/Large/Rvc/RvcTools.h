#pragma once

#include "DSP/Core/Fft.h"

#include <array>
#include <cstdint>
#include <random>
#include <vector>

namespace zygote::large
{
/** What RVC and Applio do with a voice outside of their networks. Every one of them comes out as there, unless it says why not (docs/architecture/rvc.md). */

/** Rumble below 48 Hz goes, there and back, so that nothing moves in time: Butterworth of the fifth order, with ends as scipy's filtfilt makes them. x: 16 kHz. */
void withoutRumble (std::vector<float>& x);
/** The same for a sound that never ends: once and only forwards. */
class RumbleFilter
{
public:
    void reset() { z = {}; }
    [[nodiscard]] float next (float x) noexcept;

private:
    std::array<double, 5> z {};
};

/** Moves the resonances of a voice: the envelope of every short spectrum is stretched, and all phases stay (Applio, FormantShifter). At 16 kHz. */
class FormantShift
{
public:
    static constexpr int kSize = 1024, kHop = 256;
    FormantShift();
    /** quefrency: up to where the envelope is one, in milliseconds. timbre: how far it is stretched. */
    [[nodiscard]] static bool isNeutral (double quefrency, double timbre) noexcept { return timbre == 1.0 || (int) (quefrency * 16.0) <= 0; }
    /** A whole recording, as long as before. */
    void whole (std::vector<float>& x, double quefrency, double timbre);
    /** The last samples of a sound that goes on, without waiting: where Applio comes 64 ms late, the end is put together from the spectra that are already whole, and is worked out again with the next moment.
        x: at least `wanted` + kSize samples of the original; out: the last `wanted` of them. */
    void end (const std::vector<float>& x, int wanted, double quefrency, double timbre, std::vector<float>& out);

private:
    void frame (const float* x, double quefrency, double timbre, double* sum, double* weight);
    voice::RealFft fft;
    std::vector<double> window;
    std::vector<float> piece, re, im, magnitude, phaseless, none;
};

/** Volume Envelope: the loudness of the original on what has been made, 0 all of it, 1 nothing. Half seconds of both, as librosa counts them, and straight lines between. */
void withLoudnessOf (const std::vector<float>& original, double originalRate, std::vector<float>& made, double madeRate, double keep);
/** The same while it sounds: the last half second of both, a hundredth at a time. */
class LoudnessFollower
{
public:
    void reset() { *this = {}; }
    /** power: of the original in this hundredth of a second, the mean of its squares. made: what was made of it. keep: 1 changes nothing. */
    void process (double power, float* made, int n, double keep);

private:
    static constexpr int kSteps = 50;
    std::array<double, kSteps> own {}, other {};
    int at = 0;
    double gain = 1.0;
};

/** The nearest note of the scale that Applio's Autotune knows, G1 to C6; by hertz, as there. */
[[nodiscard]] double nearestNote (double hz) noexcept;
/** Hz, 0 where nobody sings, towards the nearest note. Applio's files give silent moments the lowest note (49 Hz, so that breath begins to hum); here they stay silent, as in its live engine. */
void autotune (std::vector<double>& hz, double strength);
/** Proposed Pitch: semitones from the usual pitch of these to a wanted one, whole ones, at most an octave. */
[[nodiscard]] int proposedKey (const std::vector<double>& hz, double wanted);
/** 1 to 255, as RVC counts the pitch: steps of a mel scale from 50 to 1100 Hz. Applio's live engine counts them from 50 to 1100 mel by mistake, and tells its networks other notes than they have learnt. */
[[nodiscard]] float stepOf (double hz) noexcept;

/** What swings under the voice: sines on the running phase of the pitch and a little noise, a hundred pitches a second. */
class RvcSource
{
public:
    enum class Kind
    {
        Sine,      // one, HiFi-GAN
        Harmonics, // nine of them, MRF HiFi-GAN
        Gliding    // one that glides from pitch to pitch, RefineGAN
    };
    void prepare (Kind kind, int rate, int hop);
    [[nodiscard]] int rows() const noexcept { return kind == Kind::Harmonics ? 9 : 1; }
    /** out: rows() x (count x hop), added up from `phase` (turns), which is moved to the end. before, after: the pitches next to these, for the gliding one. grain: count x hop normal numbers for every row. */
    void make (const double* hz, int count, double before, double after, const float* grain, double& phase, std::vector<float>& out) const;

private:
    Kind kind = Kind::Sine;
    int rate = 48000, hop = 480;
};

/** Normal numbers by the dozen: Marsaglia's polar method on a small fast generator. */
class Dice
{
public:
    explicit Dice (std::uint64_t seed = 1234) : state { seed * 0x9e3779b97f4a7c15ull | 1u } {}
    void fill (float* x, std::size_t n, float scale = 1.0f) noexcept;

private:
    [[nodiscard]] double uniform() noexcept; // -1 .. 1
    std::uint64_t state;
};
} // namespace zygote::large
