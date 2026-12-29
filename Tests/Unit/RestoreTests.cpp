// Recordings that have lost something.
#include "DSP/Core/Fft.h"
#include "DSP/Engine/OfflineRender.h"
#include "Support/Networks.h"

#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <vector>

using namespace zygote::voice;
using zygote::test::singer;

namespace
{
constexpr double kRate = 44100.0;

/** Everything above a frequency is gone. */
std::vector<float> without (const std::vector<float>& x, double aboveHz)
{
    int size = 1024;
    while (size < (int) x.size())
        size *= 2;
    RealFft fft;
    fft.prepare (size);
    std::vector<float> padded (x), re ((std::size_t) fft.numBins()), im (re.size());
    padded.resize ((std::size_t) size, 0.0f);
    fft.forward (padded.data(), re.data(), im.data());
    for (std::size_t k = 0; k < re.size(); ++k)
        if ((double) k * kRate / size > aboveHz)
            re[k] = im[k] = 0.0f;
    fft.inverse (re.data(), im.data(), padded.data());
    padded.resize (x.size());
    return padded;
}

/** Power per hertz of a band, partials and breath together, in dB. */
double powerOf (const Track& t, std::size_t frame, std::size_t band, double f0)
{
    return 10.0 * std::log10 (std::pow (10.0, 0.1 * t.envelope[frame].noise[band]) + std::pow (10.0, 0.1 * t.envelope[frame].harmonic[band]) / (2.0 * f0));
}
} // namespace

TEST_CASE ("Highs that a telephone has taken away are made anew", "[restore]")
{
    const auto x = singer (kRate, 6.0, 160.0, 7), phone = without (x, 3400.0);
    Track good, bad, back;
    analyseRecording (x.data(), (int) x.size(), kRate, {}, good);
    analyseRecording (phone.data(), (int) phone.size(), kRate, {}, bad);
    REQUIRE (good.frames() == bad.frames());
    std::vector<TargetFrame> targets ((std::size_t) bad.frames());
    for (std::size_t t = 0; t < targets.size(); ++t)
    {
        targets[t].f0 = bad.f0[t];
        targets[t].slope = bad.f0[t] * 0.693147180559945 * bad.slope[t];
        targets[t].envelope = good.envelope[t];
    }
    std::vector<float> y;
    REQUIRE (renderRecording (phone.data(), (int) phone.size(), kRate, bad, targets, 1.0f, y));
    analyseRecording (y.data(), (int) y.size(), kRate, {}, back);
    double came = 0.0, now = 0.0, count = 0.0;
    for (std::size_t t = 5; t + 5 < targets.size(); ++t)
        if (good.f0[t] > 0.0 && bad.f0[t] > 0.0 && back.f0[t] > 0.0 && good.loudness[t] > -35.0f)
            for (std::size_t b = 0; b < (std::size_t) kBands; ++b)
                if (const double hz = bandAxis().centre[b]; hz > 4200.0 && hz < 11000.0)
                {
                    const double want = powerOf (good, t, b, good.f0[t]);
                    came += std::abs (powerOf (bad, t, b, good.f0[t]) - want);
                    now += std::abs (powerOf (back, t, b, good.f0[t]) - want);
                    count += 1.0;
                }
    REQUIRE (count > 1000.0);
    INFO ("lost bands, mean error: " << came / count << " dB as it came, " << now / count << " dB made anew");
    CHECK (came / count > 25.0);
    CHECK (now / count < 4.0);
    // What was there is what it was.
    const auto low = without (y, 2500.0), kept = without (phone, 2500.0);
    double difference = 0.0, power = 0.0;
    for (std::size_t i = 4410; i + 4410 < low.size(); ++i)
    {
        difference += std::pow (low[i] - kept[i], 2.0);
        power += std::pow (kept[i], 2.0);
    }
    INFO ("below 2.5 kHz the change lies " << 10.0 * std::log10 (difference / power) << " dB under the voice");
    CHECK (10.0 * std::log10 (difference / power) < -20.0);
}

TEST_CASE ("New sound takes over only where the recording has nothing", "[restore]")
{
    CHECK (DirectSynth::newShare (0.0f) == 0.0f);
    CHECK (DirectSynth::newShare (24.0f) == 0.0f);
    CHECK (DirectSynth::newShare (36.0f) == 1.0f);
    CHECK (std::abs (DirectSynth::newShare (30.0f) - 0.5f) < 1.0e-6f);
    // New breath is as loud as it is asked to be: white noise through the gains has the density of the target.
    DirectSynth synth;
    synth.prepare (kRate);
    Envelope nothing, wanted;
    nothing.clear();
    wanted.clear();
    wanted.noise.fill (-60.0f);
    NoiseShaper::Gains g;
    REQUIRE (synth.newBreathFor (nothing, wanted, g));
    Breath wind;
    const int n = 1 << 16, size = synth.shaper.size(), hop = synth.shaper.hop();
    std::vector<float> white ((std::size_t) (n + 2 * size)), out (white.size(), 0.0f);
    wind.fill ({}, false, white.data(), (int) white.size());
    for (int at = 0; at + size <= (int) white.size(); at += hop)
        synth.shaper.window (white.data() + at, g, out.data() + at);
    double power = 0.0;
    for (int i = size; i < size + n; ++i)
        power += std::pow (out[(std::size_t) i], 2.0) / n;
    const double density = 10.0 * std::log10 (power / (0.5 * kRate));
    INFO (density);
    CHECK (std::abs (density + 60.0) < 0.5);
    CHECK_FALSE (synth.newBreathFor (wanted, wanted, g));
}
