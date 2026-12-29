#include "DSP/Core/MathUtils.h"
#include "DSP/Synthesis/PartialModel.h"
#include "DSP/Representation/RepAnalyzer.h"

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <cmath>
#include <vector>

using namespace zygote::voice;

namespace
{
struct Voice
{
    std::vector<float> x;
    std::vector<double> f0;
};
/** Partials with fixed levels and crooked phases; the pitch follows a function of time. */
template <typename Pitch>
Voice make (double fs, double seconds, Pitch&& pitch)
{
    Voice v;
    const int n = (int) (fs * seconds);
    v.x.resize ((std::size_t) n);
    v.f0.resize ((std::size_t) n);
    double phase = 0.13;
    for (int i = 0; i < n; ++i)
    {
        const double f = pitch (i / fs);
        v.f0[(std::size_t) i] = f;
        double s = 0.0;
        for (int h = 1; h * f < 9000.0; ++h)
            s += 0.1 / h * std::cos (kTwoPi * h * phase + 0.4 * h * h);
        v.x[(std::size_t) i] = (float) s;
        phase += f / fs;
    }
    return v;
}
} // namespace

TEST_CASE ("The partial model takes a periodic voice apart and puts it together again", "[partials]")
{
    const double fs = 48000.0;
    const double f = GENERATE (75.0, 130.0, 260.0, 520.0, 900.0);
    const bool moving = GENERATE (false, true);
    const auto v = make (fs, 0.7, [&] (double t) { return moving ? f * std::exp2 (0.05 * std::sin (kTwoPi * 5.5 * t) + 0.3 * t) : f; });
    RepAnalyzer rep;
    rep.prepare (fs);
    PhaseTracker tracker;
    PartialFrame previous, now;
    Envelope e;
    std::vector<float> out (v.x.size(), 0.0f);
    const int hop = 557;
    int count = 0;
    for (int c = rep.longestReach(); c + rep.longestReach() < (int) v.x.size(); c += hop, ++count)
    {
        // The pitch is known to half a cent, as from a good tracker.
        const double wrong = std::exp2 ((count % 2 == 0 ? 0.5 : -0.5) / 1200.0);
        const int d = (int) (0.6 * RepAnalyzer::halfFrame (f) * fs);
        const double f0 = v.f0[(std::size_t) c] * wrong, h = d / fs;
        const double before = std::log2 (v.f0[(std::size_t) (c - d)] / v.f0[(std::size_t) c]), after = std::log2 (v.f0[(std::size_t) (c + d)] / v.f0[(std::size_t) c]);
        rep.analyse (v.x.data() + c, f0, (after - before) / (2.0 * h), (after + before) / (h * h), e, &now);
        now.seconds = c / fs;
        previous = tracker.previous();
        const auto path = tracker.advance (now);
        if (count > 0)
            renderPartials (previous, now, path, out.data() + c - hop, hop, 0.0, 1.0 / hop, fs);
    }
    double error = 0.0, power = 0.0;
    for (int i = rep.longestReach() + 2 * hop; i < rep.longestReach() + (count - 2) * hop; ++i)
    {
        const double d = v.x[(std::size_t) i] - out[(std::size_t) i];
        error += d * d;
        power += (double) v.x[(std::size_t) i] * v.x[(std::size_t) i];
    }
    INFO ("f0 " << f << (moving ? " moving" : " steady"));
    CHECK (10.0 * std::log10 (error / power) < (moving ? -30.0 : -38.0));
}

TEST_CASE ("The pitch phase meets pitch and slope at both ends", "[partials]")
{
    PhasePath p;
    p.length = 0.0116;
    p.f0 = 200.0;
    p.d0 = 900.0;
    p.f1 = 205.0;
    p.d1 = -300.0;
    const double h = 1.0e-5;
    CHECK (std::abs ((p.at (h) - p.at (0.0)) / (h * p.length) - 200.0) < 0.05);
    CHECK (std::abs ((p.at (1.0) - p.at (1.0 - h)) / (h * p.length) - 205.0) < 0.05);
}

#include "DSP/Engine/OfflineRender.h"
#include "Support/AllocationCounter.h"

#include <random>

namespace
{
/** A track with the pitch the signal was made with. */
Track trackOf (const std::vector<float>& x, const std::vector<double>& f0, double fs)
{
    RepAnalyzer rep;
    rep.prepare (fs);
    const int margin = rep.longestReach();
    std::vector<float> padded (x.size() + (std::size_t) (2 * margin), 0.0f);
    std::copy (x.begin(), x.end(), padded.begin() + margin);
    Track t;
    t.sampleRate = fs;
    t.length = (int) x.size();
    for (int i = 0;; ++i)
    {
        const int c = (int) std::lround (frameCentre (i) * fs);
        if (c >= (int) x.size())
            break;
        double f = f0[(std::size_t) c], slope = 0.0, curve = 0.0;
        if (f > 0.0)
        {
            const int d = (int) (0.6 * RepAnalyzer::halfFrame (f) * fs);
            if (c - d >= 0 && c + d < (int) x.size() && f0[(std::size_t) (c - d)] > 0.0 && f0[(std::size_t) (c + d)] > 0.0)
            {
                const double h = d / fs, b = std::log2 (f0[(std::size_t) (c - d)] / f), a = std::log2 (f0[(std::size_t) (c + d)] / f);
                slope = (a - b) / (2.0 * h);
                curve = (a + b) / (h * h);
            }
        }
        t.f0.push_back ((float) f);
        t.slope.push_back ((float) slope);
        t.curve.push_back ((float) curve);
        t.voicing.push_back (f > 0.0 ? 1.0f : 0.0f);
        rep.analyse (padded.data() + margin + c, t.f0.back(), slope, curve, t.envelope.emplace_back());
        t.loudness.push_back (loudnessOf (t.envelope.back(), f));
    }
    return t;
}

template <typename Change>
std::vector<float> convert (const std::vector<float>& x, const std::vector<double>& f0, double fs, Change&& change)
{
    const auto t = trackOf (x, f0, fs);
    std::vector<TargetFrame> targets ((std::size_t) t.frames());
    for (std::size_t i = 0; i < targets.size(); ++i)
    {
        targets[i].f0 = t.f0[i];
        targets[i].slope = t.f0[i] * 0.693147 * t.slope[i];
        targets[i].envelope = t.envelope[i];
        change ((int) i, targets[i]);
    }
    std::vector<float> y;
    CHECK (renderRecording (x.data(), (int) x.size(), fs, t, targets, 1.0f, y));
    return y;
}

std::vector<float> breathy (const Voice& v)
{
    auto x = v.x;
    std::mt19937 rng (2);
    std::normal_distribution<float> g (0.0f, 0.01f);
    for (auto& s : x)
        s += g (rng);
    return x;
}
} // namespace

TEST_CASE ("Without a conversion nothing changes", "[direct]")
{
    const double fs = GENERATE (44100.0, 48000.0, 96000.0);
    auto v = make (fs, 1.0, [] (double t) { return 160.0 * std::exp2 (0.2 * std::sin (kTwoPi * 5.0 * t)); });
    // A pause without pitch in the middle: partials have to come and go.
    for (int i = (int) (0.45 * fs); i < (int) (0.6 * fs); ++i)
    {
        v.f0[(std::size_t) i] = 0.0;
        v.x[(std::size_t) i] = 0.0f;
    }
    const auto x = breathy (v);
    const auto y = convert (x, v.f0, fs, [] (int, TargetFrame&) {});
    double worst = 0.0;
    for (std::size_t i = 0; i < x.size(); ++i)
        worst = std::max (worst, (double) std::abs (y[i] - x[i]));
    CHECK (worst < 2.0e-5);
}

TEST_CASE ("The pitch moves and the envelope stays", "[direct]")
{
    const double fs = 48000.0;
    const double semitones = GENERATE (-7.0, -2.0, 0.5, 3.0, 7.0, 12.0);
    const double ratio = std::exp2 (semitones / 12.0);
    const auto v = make (fs, 1.2, [] (double t) { return 170.0 * std::exp2 (0.05 * std::sin (kTwoPi * 5.5 * t)); });
    const auto y = convert (v.x, v.f0, fs, [&] (int, TargetFrame& t) { t.f0 *= ratio; t.slope *= ratio; });
    // Analysed with the pitch it should have: were it another one, the partials would not be where they are looked for.
    RepAnalyzer rep;
    rep.prepare (fs);
    Envelope a, b;
    double off = 0.0, clean = 0.0;
    int frames = 0;
    for (int c = 12000; c + 6000 < (int) y.size(); c += 600, ++frames)
    {
        const double f = v.f0[(std::size_t) c];
        const int d = 300;
        const double h = d / fs, lo = std::log2 (v.f0[(std::size_t) (c - d)] / f), hi = std::log2 (v.f0[(std::size_t) (c + d)] / f);
        rep.analyse (v.x.data() + c, f, (hi - lo) / (2 * h), (hi + lo) / (h * h), a);
        rep.analyse (y.data() + c, f * ratio, (hi - lo) / (2 * h), (hi + lo) / (h * h), b);
        for (int k = 14; k < 50; ++k) // 400 Hz to 4 kHz
        {
            off += std::pow (a.harmonic[(std::size_t) k] - b.harmonic[(std::size_t) k], 2.0) / 36.0;
            clean += (b.harmonic[(std::size_t) k] - (b.noise[(std::size_t) k] + 10.0 * std::log10 (f * ratio))) / 36.0;
        }
    }
    INFO ("semitones " << semitones << ": envelope off by " << std::sqrt (off / frames) << " dB, partials over noise " << clean / frames << " dB");
    CHECK (std::sqrt (off / frames) < 1.5);
    CHECK (clean / frames > 28.0);
}

TEST_CASE ("The noise envelope follows its target", "[direct]")
{
    const double fs = 48000.0;
    std::mt19937 rng (8);
    std::normal_distribution<float> g (0.0f, 0.05f);
    std::vector<float> x (60000);
    for (auto& s : x)
        s = g (rng);
    const std::vector<double> f0 (x.size(), 0.0);
    const auto y = convert (x, f0, fs, [] (int, TargetFrame& t) { for (int b = 0; b < kBands; ++b) t.envelope.noise[(std::size_t) b] += b < 40 ? -12.0f : 6.0f; });
    RepAnalyzer rep;
    rep.prepare (fs);
    Envelope a, b;
    std::array<double, (std::size_t) kBands> pa {}, pb {};
    for (int c = 8000; c + 4000 < (int) y.size(); c += 512)
    {
        rep.analyse (x.data() + c, 0.0, 0.0, 0.0, a);
        rep.analyse (y.data() + c, 0.0, 0.0, 0.0, b);
        for (std::size_t k = 0; k < pa.size(); ++k)
        {
            pa[k] += std::pow (10.0, 0.1 * a.noise[k]);
            pb[k] += std::pow (10.0, 0.1 * b.noise[k]);
        }
    }
    for (const int k : { 15, 25, 34, 46, 60, 75 })
        CHECK (std::abs (10.0 * std::log10 (pb[(std::size_t) k] / pa[(std::size_t) k]) - (k < 40 ? -12.0 : 6.0)) < 0.7);
}

TEST_CASE ("Direct synthesis does not allocate and stays finite", "[direct][rt]")
{
    const double fs = 48000.0;
    Decomposer source;
    source.prepare (fs);
    DirectSynth synth;
    synth.prepare (fs);
    PartialFrame p, old;
    old.silence();
    Envelope e;
    TargetFrame t;
    std::vector<float> x (1200, 0.1f), rest (1200), y (1200);
    std::mt19937 rng (1);
    std::uniform_real_distribution<double> u (0.0, 1.0);
    float worst = 0.0f;
    const zygote::test::ScopedAllocationCounter count;
    for (int i = 0; i < 400; ++i)
    {
        p.silence();
        p.f0 = u (rng) < 0.3 ? 0.0 : 50.0 * std::exp2 (4.5 * u (rng));
        p.slope = p.f0 * (u (rng) - 0.5) * 10.0;
        p.count = p.f0 > 0.0 ? std::min ((int) (20000.0 / p.f0), kMaxPartials) : 0;
        p.seconds = i * 557 / fs;
        for (int k = 1; k <= p.count; ++k)
            p.re[(std::size_t) k] = (float) (0.02 * (u (rng) - 0.5));
        e.clear();
        t.envelope.clear();
        t.f0 = u (rng) < 0.1 ? 0.0 : p.f0 * std::exp2 (2.0 * u (rng) - 1.0);
        t.slope = p.slope;
        PhasePath path;
        source.frame (p, path, x.data(), rest.data(), 557);
        std::fill (y.begin(), y.end(), 0.0f);
        synth.partials (old, p, path, e, t, y.data(), 557);
        NoiseShaper::Gains g;
        DirectSynth::gainsFor (e, t.envelope, g);
        synth.shaper.window (rest.data(), g, y.data());
        old = p;
        for (const float v : y)
            worst = std::max (worst, std::isfinite (v) ? std::abs (v) : 1.0e9f);
    }
    CHECK (count.allocations() == 0);
    CHECK (worst < 100.0f);
}

TEST_CASE ("A new resonance rings after the pulse, not before it", "[synthesis]")
{
    // The same pulses through two throats. What is made of the first with the envelopes of the second has to be the second,
    // wave for wave, not only level for level.
    const double fs = 48000.0;
    const double f = GENERATE (90.0, 140.0, 220.0);
    const auto throat = [&] (std::initializer_list<std::pair<double, double>> formants) {
        const int n = (int) (0.8 * fs);
        std::vector<double> y ((std::size_t) n, 0.0);
        double phase = 0.0;
        for (int i = 0; i < n; ++i) // band-limited pulses with a slope of 9 dB per octave
        {
            for (int h = 1; h * f < 12000.0; ++h)
                y[(std::size_t) i] += 0.05 * std::pow (h, -0.75) * std::cos (kTwoPi * h * phase);
            phase += f / fs;
        }
        for (const auto& [hz, width] : formants)
        {
            const double r = std::exp (-kPi * width / fs), a1 = -2.0 * r * std::cos (kTwoPi * hz / fs), a2 = r * r, g = 1.0 + a1 + a2;
            double y1 = 0.0, y2 = 0.0;
            for (auto& v : y)
            {
                const double w = g * v - a1 * y1 - a2 * y2;
                y2 = y1;
                y1 = w;
                v = w;
            }
        }
        std::vector<float> out;
        for (const double v : y)
            out.push_back ((float) v);
        return out;
    };
    const auto a = throat ({ { 650.0, 90.0 }, { 1100.0, 110.0 }, { 2500.0, 160.0 } }), b = throat ({ { 420.0, 80.0 }, { 1800.0, 120.0 }, { 2900.0, 170.0 } });
    const std::vector<double> pitch (a.size(), f);
    const auto ta = trackOf (a, pitch, fs), tb = trackOf (b, pitch, fs);
    std::vector<TargetFrame> targets ((std::size_t) ta.frames());
    for (std::size_t t = 0; t < targets.size(); ++t)
        targets[t] = { f, 0.0, tb.envelope[t] };
    std::vector<float> y;
    REQUIRE (renderRecording (a.data(), (int) a.size(), fs, ta, targets, 1.0f, y));
    double error = 0.0, power = 0.0, lag = 0.0;
    // Up to a common delay of less than half a millisecond, which no ear knows of.
    double best = 1.0e30;
    for (double d = -24.0; d <= 24.0; d += 0.5)
    {
        double e = 0.0, p = 0.0;
        for (int i = 9600; i < 28800; ++i)
        {
            const double at = i + d;
            const auto k = (std::size_t) at;
            const double v = y[k] + (at - (double) k) * (y[k + 1] - y[k]);
            e += (v - b[(std::size_t) i]) * (v - b[(std::size_t) i]);
            p += (double) b[(std::size_t) i] * b[(std::size_t) i];
        }
        if (e < best)
        {
            best = e;
            error = e;
            power = p;
            lag = d;
        }
    }
    INFO ("f0 " << f << ": " << 10.0 * std::log10 (error / power) << " dB at a lag of " << lag);
    CHECK (10.0 * std::log10 (error / power) < -12.0);
}
