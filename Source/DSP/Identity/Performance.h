#pragma once

#include "DSP/Analysis/VoiceTrack.h"
#include "DSP/Neural/CoreNet.h"

namespace zygote::voice
{
/** What is normal for a voice. The performance is what departs from it: a loud note of a quiet singer and one of a loud singer are
    the same to the network. */
struct VoiceNormal
{
    double top = -20.0;                        // loudness that the voice reaches in one frame of twenty, dB
    double mu = 7.6, sd = 0.2;                 // log2 of the pitch in hertz: median, half the distance of the 16 and 84 % points
    double clear = 15.0, clearSpread = 5.0;    // harmonics over noise, 0.5 to 4 kHz, dB
    double tilt = 15.0, tiltSpread = 5.0;      // 0.3-1.2 kHz against 2.5-6 kHz, dB
};

/** Clearness and tilt of one voiced frame. */
struct FrameStyle
{
    float clear = 0.0f, tilt = 0.0f;
};
[[nodiscard]] FrameStyle styleOf (const Envelope& e, double f0) noexcept;

/** False when there is hardly any voice in it. */
[[nodiscard]] bool normalOf (const std::vector<const Track*>& tracks, VoiceNormal& out);

/** Turns the measurements of a frame into the eight numbers the core hears (ML/zvista/batches.py, performance()). The style is
    smoothed over 80 ms of voice, causally, so it is phrase and effort, not vowel. */
class PerformanceReader
{
public:
    void reset() noexcept { started = false; }
    /** sounding: the pitch that will be heard, in hertz (the target's, not the source's). */
    void read (double f0, double slope, double voicing, double loudness, const FrameStyle& style, const VoiceNormal& normal, double sounding, std::array<float, (std::size_t) kPerformance>& out) noexcept;

private:
    bool started = false;
    double clear = 0.0, tilt = 0.0;
};

/** How much a frame is heard: 0..1, harmonics and noise. */
struct Audibility
{
    float harmonic = 0.0f, noise = 0.0f;
};
[[nodiscard]] Audibility audibilityOf (double loudness, double top, bool voiced) noexcept;

/** Below this nothing is heard, in dB under the loudness of the frame: levels of partials, and densities of noise per hertz. At equal
    power a density reads 10 log10 (2 f0) lower than a partial, about 25 dB. */
inline constexpr float kFloor = -75.0f, kNoiseFloor = -100.0f;
/** Envelopes relative to the loudness of the frame, as the networks see them. */
void relative (const Envelope& e, float loudness, std::array<float, (std::size_t) kEnvelope>& out) noexcept;
} // namespace zygote::voice
