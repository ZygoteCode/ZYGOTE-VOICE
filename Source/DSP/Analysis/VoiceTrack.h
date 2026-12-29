#pragma once

#include "DSP/Representation/RepAnalyzer.h"

#include <vector>

namespace zygote::voice
{
/** Frame clock of every engine and network: 512 samples at 44.1 kHz, 11.6 ms, whatever the rate of the host. Frame t covers the
    time from t to t + 1 frames and is centred in the middle, as the mel spectrogram of the vocoder is. */
inline constexpr double kFrameSeconds = 512.0 / 44100.0;
[[nodiscard]] inline double frameCentre (int t) noexcept { return (t + 0.5) * kFrameSeconds; }

struct TrackSettings
{
    double lowestHz = 60.0, highestHz = 1100.0;
    int lookaheadFrames = 16; // of the pitch decision, 2.5 ms each
};

/** Pitch at the frame centres from the denser decisions of the tracker. */
class PitchCurve
{
public:
    void clear() noexcept;
    void add (double seconds, double f0, bool voiced, double voicing);
    struct Point
    {
        double f0 = 0.0, slope = 0.0, curve = 0.0, voicing = 0.0; // Hz (0 = unvoiced), octaves per second (per second), 0..1
    };
    /** Monotonic access is fast; any time is allowed. */
    [[nodiscard]] Point at (double seconds) const noexcept;
    [[nodiscard]] int size() const noexcept { return (int) time.size(); }

private:
    [[nodiscard]] double logPitch (double seconds) const noexcept;
    std::vector<double> time, logF0, voicings;
    std::vector<int> good; // indices of voiced decisions
    std::vector<char> voicedFlag;
};

/** A whole recording in the representation of Z-VISTA. */
struct Track
{
    double sampleRate = 0.0;
    int length = 0; // samples
    std::vector<float> f0, slope, curve, voicing, loudness;
    std::vector<Envelope> envelope;
    std::vector<std::array<float, (std::size_t) kBands>> plain; // see RepAnalyzer::plain
    [[nodiscard]] int frames() const noexcept { return (int) f0.size(); }
};

/** Offline analysis (reference voices, files, training data). Allocates; not for the audio thread. Rates from 32 to 192 kHz. */
void analyseRecording (const float* x, int length, double sampleRate, const TrackSettings& settings, Track& out);
} // namespace zygote::voice
