#include "DSP/Analysis/VoiceTrack.h"
#include "Support/AllocationCounter.h"

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <cmath>
#include <random>

using namespace zygote::voice;

namespace
{
/** A voice whose envelopes are known: partials with a smooth level curve and white-ish noise of a known density. */
struct Known
{
    double fs = 48000.0;
    std::vector<float> x;
    std::vector<double> f0; // per sample
};

double levelAt (double hz) { return -26.0 - 5.0 * std::log2 (std::max (hz, 200.0) / 200.0) + 10.0 * std::exp (-0.5 * std::pow (std::log2 (hz / 700.0) / 0.25, 2.0)) + 8.0 * std::exp (-0.5 * std::pow (std::log2 (hz / 2800.0) / 0.2, 2.0)); }

template <typename Pitch>
Known make (double fs, double seconds, double noiseDb, Pitch&& pitch)
{
    Known k;
    k.fs = fs;
    const int n = (int) (fs * seconds);
    k.x.assign ((std::size_t) n, 0.0f);
    k.f0.resize ((std::size_t) n);
    std::mt19937 rng (5);
    std::normal_distribution<double> g (0.0, std::sqrt (0.5 * fs * std::pow (10.0, 0.1 * noiseDb)));
    double phase = 0.0;
    for (int i = 0; i < n; ++i)
    {
        const double f = pitch (i / fs);
        k.f0[(std::size_t) i] = f;
        phase += f / fs;
        double s = g (rng);
        for (int h = 1; h * f < 0.45 * fs; ++h)
            s += std::pow (10.0, 0.05 * levelAt (h * f)) * std::cos (kTwoPi * h * phase + 0.7 * h * h);
        k.x[(std::size_t) i] = (float) s;
    }
    return k;
}

struct Error
{
    double harmonicBias = 0.0, harmonicRms = 0.0, noiseBias = 0.0;
};
Error measure (const Known& k, double noiseDb)
{
    RepAnalyzer rep;
    rep.prepare (k.fs);
    Envelope e;
    Error r;
    int count = 0;
    std::array<double, (std::size_t) kBands> noise {};
    int frames = 0;
    for (int c = rep.longestReach(); c + rep.longestReach() < (int) k.x.size(); c += 512, ++frames)
    {
        const double f = k.f0[(std::size_t) c];
        const int d = (int) (0.6 * RepAnalyzer::halfFrame (f) * k.fs);
        const double h = d / k.fs, before = std::log2 (k.f0[(std::size_t) (c - d)] / f), after = std::log2 (k.f0[(std::size_t) (c + d)] / f);
        rep.analyse (k.x.data() + c, f, (after - before) / (2.0 * h), (after + before) / (h * h), e);
        for (int b = 0; b < kBands; ++b)
        {
            const double hz = bandAxis().centre[(std::size_t) b];
            noise[(std::size_t) b] += std::pow (10.0, 0.1 * e.noise[(std::size_t) b]);
            // Judged near a partial (between two of them nobody can know the envelope) and well above the noise.
            const double inBin = noiseDb + 10.0 * std::log10 (1.5 / (2.0 * RepAnalyzer::halfFrame (f))); // noise that falls on a partial
            if (hz < 0.9 * f || hz > 8000.0 || std::abs (hz - f * std::round (hz / f)) > std::min (0.15 * f, 25.0) || levelAt (hz) < inBin + 20.0)
                continue;
            const double off = e.harmonic[(std::size_t) b] - levelAt (hz);
            r.harmonicBias += off;
            r.harmonicRms += off * off;
            ++count;
        }
    }
    r.harmonicBias /= count;
    r.harmonicRms = std::sqrt (r.harmonicRms / count);
    int bands = 0;
    for (int b = 0; b < kBands; ++b)
        if (const double hz = bandAxis().centre[(std::size_t) b]; hz > 300.0 && hz < 8000.0)
        {
            r.noiseBias += 10.0 * std::log10 (noise[(std::size_t) b] / frames) - noiseDb;
            ++bands;
        }
    r.noiseBias /= bands;
    return r;
}
} // namespace

TEST_CASE ("Bands cover the axis in half critical bands", "[rep]")
{
    const auto& a = bandAxis();
    CHECK (std::abs (a.centre.front() - 60.0) < 1.0e-6);
    CHECK (std::abs (a.centre.back() - 20000.0) < 1.0e-3);
    for (int b = 1; b < kBands; ++b)
        CHECK (a.centre[(std::size_t) b] > a.centre[(std::size_t) b - 1]);
    CHECK (std::abs (BandAxis::position (a.centre[37]) - 37.0) < 1.0e-6);
}

TEST_CASE ("Known harmonics and noise come back", "[rep]")
{
    const double fs = GENERATE (44100.0, 48000.0);
    constexpr double noise = -95.0, audible = -80.0; // a moving pitch leaves traces 60 dB below the partials: judged with the noise of a clear voice
    const auto steady = [] (double f) { return [f] (double) { return f; }; };
    const auto vibrato = [] (double f) { return [f] (double t) { return f * std::exp2 (100.0 / 1200.0 * std::sin (kTwoPi * 6.0 * t)); }; };
    for (const double f : { 70.0, 110.0, 220.0, 440.0, 880.0 })
    {
        const auto a = measure (make (fs, 0.8, noise, steady (f)), noise), b = measure (make (fs, 0.8, audible, vibrato (f)), audible);
        INFO ("f0 " << f << " fs " << fs << " steady " << a.harmonicBias << " / " << a.harmonicRms << " noise " << a.noiseBias << ", vibrato " << b.harmonicBias << " / " << b.harmonicRms << " noise " << b.noiseBias);
        CHECK (std::abs (a.harmonicBias) < 0.5);
        CHECK (a.harmonicRms < 1.2);
        CHECK (std::abs (a.noiseBias) < 1.0);
        CHECK (std::abs (b.harmonicBias) < 0.7);
        CHECK (b.harmonicRms < 1.5);
        CHECK (std::abs (b.noiseBias) < 1.5);
    }
}

TEST_CASE ("Noise alone is noise at its level", "[rep]")
{
    const double fs = GENERATE (44100.0, 48000.0);
    std::mt19937 rng (3);
    std::normal_distribution<float> g (0.0f, 0.1f);
    std::vector<float> x (40000);
    for (auto& v : x)
        v = g (rng);
    RepAnalyzer rep;
    rep.prepare (fs);
    std::array<double, (std::size_t) kBands> sum {};
    Envelope e;
    int n = 0;
    for (int c = 2000; c < 38000; c += 512, ++n)
    {
        rep.analyse (x.data() + c, 0.0, 0.0, 0.0, e);
        for (int b = 0; b < kBands; ++b)
            sum[(std::size_t) b] += std::pow (10.0, 0.1 * e.noise[(std::size_t) b]);
        CHECK (e.harmonic[10] == kFloorDb);
    }
    const double expected = 10.0 * std::log10 (0.01 / (0.5 * fs));
    double mean = 0.0;
    for (int b = 20; b < kBands; ++b)
        mean += 10.0 * std::log10 (sum[(std::size_t) b] / n) - expected;
    CHECK (std::abs (mean / (kBands - 20)) < 0.3);
}

TEST_CASE ("Analysis neither allocates nor fails on extreme input", "[rep][rt]")
{
    RepAnalyzer rep;
    rep.prepare (48000.0);
    std::vector<float> x (20000, 0.0f);
    Envelope e;
    const zygote::test::ScopedAllocationCounter count;
    for (const double f : { 0.0, 30.0, 50.0, 61.3, 199.0, 333.3, 800.0, 1199.0, 1500.0 })
        for (const double s : { -40.0, -12.0, 0.0, 12.0, 40.0 })
            for (const double q : { -5000.0, 0.0, 5000.0 })
                rep.analyse (x.data() + 10000, f, s, q, e);
    CHECK (count.allocations() == 0);
    for (const float v : e.harmonic)
        CHECK (std::isfinite (v));
    // The farthest sample read stays inside the promised reach.
    for (const double f : { 50.0, 60.0, 75.0, 110.0, 440.0, 1200.0 })
    {
        const int reach = rep.reach (f);
        std::vector<float> tight ((std::size_t) (2 * reach + 1), 0.25f);
        // Outside the promised samples lies something that would show.
        for (int i = 0; i < 64; ++i)
        {
            tight.insert (tight.begin(), 1.0e30f);
            tight.push_back (1.0e30f);
        }
        for (const double s : { -40.0, -12.0, 0.0, 12.0, 40.0 })
            for (const double q : { -5000.0, -100.0, 0.0, 100.0, 5000.0 })
            {
                rep.analyse (tight.data() + 64 + reach, f, s, q, e);
                for (const float v : e.noise)
                    CHECK (v < 100.0f);
            }
    }
}

TEST_CASE ("A recording is tracked and aligned", "[track]")
{
    const double fs = GENERATE (44100.0, 48000.0, 96000.0);
    const auto k = make (fs, 1.2, -95.0, [] (double t) { return 180.0 * std::exp2 (0.3 * t); });
    Track t;
    analyseRecording (k.x.data(), (int) k.x.size(), fs, {}, t);
    CHECK (t.frames() == (int) (1.2 / kFrameSeconds));
    int good = 0, judged = 0;
    for (int i = 10; i < t.frames() - 10; ++i, ++judged)
    {
        const double truth = k.f0[(std::size_t) std::lround (frameCentre (i) * fs)];
        if (t.f0[(std::size_t) i] > 0.0f && std::abs (1200.0 * std::log2 (t.f0[(std::size_t) i] / truth)) < 10.0)
            ++good;
    }
    CHECK (good == judged);
}
