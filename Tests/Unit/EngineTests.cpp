#include "DSP/Engine/VoiceEngine.h"
#include "Support/AllocationCounter.h"
#include "Support/Networks.h"
#include "Support/Signals.h"

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <cmath>

using namespace zygote::voice;
using namespace zygote::test;

namespace
{
constexpr double fs = 48000.0;

struct Nets
{
    std::array<QualitySetup, (std::size_t) kNumQualities> setup;
    Nets()
    {
        const std::vector<int> ear[] = { { 1, 1 }, { 2, 1 }, { 3, 3 } }, heart[] = { { 0, 0 }, { 1, 1 }, { 3, 2 } };
        for (int q = 0; q < kNumQualities; ++q)
        {
            setup[(std::size_t) q].listener = randomListener (ear[q], 5);
            setup[(std::size_t) q].core = randomCore (heart[q], (unsigned) (6 + q));
            setup[(std::size_t) q].pitchLookahead = q * 6;
        }
        setup[0].quick = true; // as NetworkStore sets it
        setup[0].lowestHz = 75.0;
        setup[0].slopeReach = 0.006;
    }
};
std::shared_ptr<const VoiceSet> voiceFor (const Nets& nets, double pitch, unsigned seed)
{
    const auto x = singer (fs, 2.5, pitch, seed, 1.15);
    auto set = std::make_shared<VoiceSet>();
    ReferenceTake take;
    analyseRecording (x.data(), (int) x.size(), fs, {}, take.track);
    VoiceNormal n;
    REQUIRE (normalOf ({ &take.track }, n));
    std::string error;
    for (std::size_t q = 0; q < set->model.size(); ++q)
    {
        take.content = listen (nets.setup[q].listener, take.track, n.top);
        set->model[q] = buildVoice (nets.setup[q].core, { take }, 1.0, error);
        REQUIRE (set->model[q] != nullptr);
    }
    return set;
}

/** Stereo run in blocks; between (block number) may change things. */
template <typename Between>
std::array<std::vector<float>, 2> run (VoiceEngine& e, const std::vector<float>& l, const std::vector<float>& r, int block, Between&& between)
{
    std::array<std::vector<float>, 2> y { l, r };
    int b = 0;
    for (int at = 0; at < (int) l.size(); at += block, ++b)
    {
        between (b);
        float* io[2] { y[0].data() + at, y[1].data() + at };
        e.process (io, 2, std::min (block, (int) l.size() - at));
    }
    return y;
}
const auto nothing = [] (int) {};
} // namespace

TEST_CASE ("Bypass and a dry mix give the stereo original, late but exact", "[engine]")
{
    const Nets nets;
    VoiceEngine e;
    ParamSet p;
    if (GENERATE (true, false))
        p.set (Param::Bypass, 1.0);
    else
        p.set (Param::Mix, 0.0);
    e.setParameters (p);
    e.prepare (fs, 256, nets.setup);
    e.setVoice (VoiceEngine::TargetA, voiceFor (nets, 220.0, 4));
    const auto l = singer (fs, 1.0, 120.0, 1), r = singer (fs, 1.0, 180.0, 2);
    const auto y = run (e, l, r, 256, nothing);
    double worst = 0.0;
    for (int i = e.latency(); i < (int) l.size(); ++i)
        worst = std::max ({ worst, (double) std::abs (y[0][(std::size_t) i] - l[(std::size_t) (i - e.latency())]), (double) std::abs (y[1][(std::size_t) i] - r[(std::size_t) (i - e.latency())]) });
    CHECK (worst < 1.0e-6);
}

TEST_CASE ("A finished sound takes its place, whether the engine works beside it or rests", "[engine]")
{
    const Nets nets;
    const auto l = singer (fs, 1.2, 140.0), finished = singer (fs, 1.2, 220.0, 9);
    ParamSet p;
    p.set (Param::Quality, (double) Quality::High);
    p.set (Param::ConvertOn, 0.0);
    p.set (Param::RestoreOn, GENERATE (0.0, 1.0));
    p.set (Param::Mix, GENERATE (100.0, 60.0));
    p.set (Param::OutputGain, -4.0);
    std::array<std::array<std::vector<float>, 2>, 2> y;
    for (const bool rests : { false, true })
    {
        VoiceEngine e;
        e.setParameters (p);
        e.prepare (fs, 1024, nets.setup);
        e.offline.sound[0] = &finished;
        e.offline.rests = rests;
        y[rests ? 1 : 0] = run (e, l, l, 1024, nothing);
    }
    CHECK (y[0] == y[1]);
    CHECK (std::any_of (y[0][0].begin(), y[0][0].end(), [] (float v) { return std::abs (v) > 0.01f; }));
}

TEST_CASE ("A change of quality is one short fade without a gap or a click", "[engine]")
{
    const Nets nets;
    VoiceEngine e;
    ParamSet p;
    p.set (Param::Quality, 0);
    e.setParameters (p);
    e.prepare (fs, 256, nets.setup);
    e.setVoice (VoiceEngine::TargetA, voiceFor (nets, 220.0, 4));
    const int before = e.latency();
    const auto x = singer (fs, 3.0, 130.0, 1);
    const auto y = run (e, x, x, 256, [&] (int b) {
        if (b == 200)
        {
            p.set (Param::Quality, 2);
            e.setParameters (p);
        }
    });
    CHECK (e.latency() > before);
    CHECK (e.latency() == e.latencyOf (Quality::High));
    float step = 0.0f, own = 0.0f;
    for (std::size_t i = 1; i < x.size(); ++i)
        (i > 40000 && i < 90000 ? step : own) = std::max (i > 40000 && i < 90000 ? step : own, std::abs (y[0][i] - y[0][i - 1]));
    CHECK (step < 1.5f * own);
}

TEST_CASE ("Voices come and go while the sound runs, nothing is allocated on the audio thread", "[engine][rt]")
{
    const Nets nets;
    VoiceEngine e;
    ParamSet p;
    p.set (Param::LayerOn, 1);
    p.set (Param::LayerPan, 40);
    p.set (Param::LayerDelay, 20);
    e.setParameters (p);
    e.prepare (fs, 128, nets.setup);
    auto a = voiceFor (nets, 220.0, 4), b = voiceFor (nets, 150.0, 9);
    const auto x = singer (fs, 1.5, 130.0, 1);
    std::vector<float> l = x, r = x;
    std::weak_ptr<const VoiceSet> watch = a;
    std::size_t allocations = 0;
    for (int at = 0, k = 0; at + 128 <= (int) x.size(); at += 128, ++k)
    {
        if (k == 40)
            e.setVoice (VoiceEngine::TargetA, std::move (a));
        if (k == 160)
        {
            e.setVoice (VoiceEngine::TargetB, b);
            p.set (Param::Blend, 50);
        }
        if (k == 300)
            e.setVoice (VoiceEngine::TargetA, b);
        if (k == 420)
            e.setVoice (VoiceEngine::TargetB, nullptr);
        if (k % 90 == 0)
            p.set (Param::Quality, (k / 90) % 3);
        e.setParameters (p);
        float* io[2] { l.data() + at, r.data() + at };
        {
            const ScopedAllocationCounter count;
            e.process (io, 2, 128);
            allocations += count.allocations();
        }
        e.collect();
        if (k > 301)
            CHECK (watch.expired()); // the old voice is gone as soon as nobody looks at it
    }
    CHECK (allocations == 0);
    for (const float v : l)
        CHECK ((std::isfinite (v) && std::abs (v) < 8.0f));
}

TEST_CASE ("Input that is no number, silence and overload do no harm", "[engine]")
{
    const Nets nets;
    VoiceEngine e;
    e.prepare (fs, 256, nets.setup);
    e.setVoice (VoiceEngine::TargetA, voiceFor (nets, 220.0, 4));
    auto x = singer (fs, 2.0, 130.0, 1);
    for (int i = 20000; i < 20400; ++i)
        x[(std::size_t) i] = i % 3 == 0 ? std::nanf ("") : 1.0e30f * (float) (i % 2);
    for (int i = 40000; i < 52000; ++i)
        x[(std::size_t) i] = 0.0f;
    const auto y = run (e, x, x, 256, nothing);
    bool finite = true;
    for (const float v : y[0])
        finite = finite && std::isfinite (v);
    CHECK (finite);
    float late = 0.0f;
    for (std::size_t i = 80000; i < y[0].size(); ++i)
        late = std::max (late, std::abs (y[0][i]));
    CHECK (late < 8.0f); // and it recovers
    CHECK (late > 0.001f);
}

TEST_CASE ("Live answers within 80 ms", "[engine]")
{
    // Two frames of the future for the listener and none for the core: what the trained Live networks have (ML/zvista/net.py).
    const Nets nets;
    for (const double rate : { 44100.0, 48000.0, 96000.0 })
    {
        Pipeline p;
        p.prepare (rate, nets.setup[0]);
        CHECK (1000.0 * p.latency() / rate < 80.0);
    }
}

TEST_CASE ("At 0 % nothing is converted", "[engine]")
{
    const Nets nets;
    VoiceEngine e;
    ParamSet p;
    p.set (Param::Quality, 0);
    p.set (Param::Similarity, 0);
    p.set (Param::PitchMode, 2);
    e.setParameters (p);
    e.prepare (fs, 256, nets.setup);
    e.setVoice (VoiceEngine::TargetA, voiceFor (nets, 220.0, 4));
    const auto x = singer (fs, 2.5, 130.0, 1);
    const auto same = run (e, x, x, 256, nothing)[0];
    double worst = 0.0;
    for (std::size_t i = (std::size_t) e.latency() + 24000; i < x.size(); ++i)
        worst = std::max (worst, (double) std::abs (same[i] - x[i - (std::size_t) e.latency()]));
    CHECK (worst < 1.0e-4);
}

TEST_CASE ("The gauges say how far the way to the voice was", "[engine]")
{
    const Nets nets;
    const auto x = singer (fs, 4.0, 130.0, 1);
    const auto voice = voiceFor (nets, 220.0, 4);
    float last = 2.0f;
    for (const int similarity : { 100, 50, 0 })
    {
        VoiceEngine e;
        ParamSet p;
        p.set (Param::Quality, 0);
        p.set (Param::Similarity, similarity);
        p.set (Param::Articulation, 0);
        p.set (Param::Stability, 0);
        e.setParameters (p);
        e.prepare (fs, 256, nets.setup);
        e.setVoice (VoiceEngine::TargetA, voice);
        (void) run (e, x, x, 256, nothing);
        const auto& s = e.telemetry().frame;
        CHECK (std::abs (s.identity - 0.01f * (float) similarity) < 0.04f);
        CHECK (s.identity < last);
        if (similarity == 100)
            CHECK (s.drift < 0.5f);
        last = s.identity;
    }
}

TEST_CASE ("The material can be told instead of guessed", "[engine]")
{
    const Nets nets;
    const auto x = singer (fs, 2.0, 130.0, 1);
    const auto voice = voiceFor (nets, 220.0, 4);
    for (const int material : { 1, 2 })
    {
        VoiceEngine e;
        ParamSet p;
        p.set (Param::Quality, 0);
        p.set (Param::Material, material);
        e.setParameters (p);
        e.prepare (fs, 256, nets.setup);
        e.setVoice (VoiceEngine::TargetA, voice);
        (void) run (e, x, x, 256, nothing);
        CHECK (e.telemetry().frame.singing == (material == 2));
        // Sung melodies move by whole octaves only, speech by the distance of the voices.
        const double steps = 12.0 * std::log2 (e.telemetry().frame.targetF0 / e.telemetry().frame.sourceF0);
        if (material == 2 && e.telemetry().frame.sourceF0 > 0.0)
            CHECK (std::abs (steps - 12.0 * std::round (steps / 12.0)) < 0.01);
    }
}

TEST_CASE ("Songs and speech are told apart as in the laboratory", "[engine]")
{
    // The answers of ML/tests/e36_material_fit.py for two pitch curves: notes with vibrato, and falling phrases.
    const auto song = [] (int i) { return i % 100 < 70 ? std::exp2 ((8400.0 + 300.0 * ((i / 100) % 4) + 40.0 * std::sin (6.28318530717959 * i / 15.0) - std::max (0, 10 - i % 100) * 30.0) / 1200.0) : 0.0; };
    const auto talk = [] (int i) { return i % 65 < 45 ? std::exp2 ((8400.0 + 200.0 * ((i / 65) % 3) - 12.0 * (i % 65) + 60.0 * std::sin (6.28318530717959 * i / 23.0)) / 1200.0) : 0.0; };
    const auto listenTo = [] (const auto& curve, std::vector<std::pair<int, double>> want, bool sung) {
        MaterialObserver m;
        for (int i = 0; i <= want.back().first; ++i)
        {
            m.add (curve (i));
            for (const auto& [at, score] : want)
                if (at == i)
                    CHECK (std::abs (m.score() - score) < 2.0e-3);
            if (sung)
                CHECK (! m.speaking());
        }
        CHECK (m.singing() == sung);
        CHECK (m.speaking() == ! sung);
    };
    listenTo (song, { { 30, -0.0179 }, { 69, 3.1420 }, { 160, 2.4113 }, { 330, 1.5143 }, { 569, 2.8359 } }, true);
    listenTo (talk, { { 30, -0.0465 }, { 69, -1.7539 }, { 160, -1.9640 }, { 330, -2.3639 }, { 564, -2.2402 } }, false);
    // What an earlier session has told holds from the first note on.
    for (const bool sung : { false, true })
    {
        MaterialObserver m;
        m.reset (true, sung);
        for (int i = 0; i < 60; ++i)
        {
            m.add (sung ? song (i) : talk (i));
            CHECK (m.speaking() == ! sung);
        }
    }
}

TEST_CASE ("A song without a pause is in its key from the first note on", "[engine]")
{
    // At first nobody knows that this is singing; a voice that is moved by the distance of two speakers would be off key.
    const Nets nets;
    std::vector<float> x ((std::size_t) (9.0 * fs));
    {
        const double notes[] = { 0.0, 4.0, 7.0, 5.0, 2.0, 0.0, -3.0, 0.0 };
        double phase = 0.0;
        for (std::size_t i = 0; i < x.size(); ++i)
        {
            const double t = (double) i / fs, at = std::fmod (t, 0.6);
            const int k = (int) (t / 0.6);
            const double here = notes[k % 8], before = notes[(k + 7) % 8], glide = std::min (1.0, at / 0.06);
            phase += 150.0 * std::exp2 ((before + glide * (here - before) + 0.4 * std::sin (6.28318530718 * 5.5 * t)) / 12.0) / fs;
            double s = 0.0;
            for (int h = 1; h < 40; ++h)
                s += std::cos (6.28318530718 * h * phase + 0.3 * h) / h / (1.0 + std::pow ((h * 150.0 - 700.0) / 500.0, 2.0));
            x[i] = (float) (0.1 * s);
        }
    }
    VoiceEngine e;
    ParamSet p;
    p.set (Param::Quality, 0);
    e.setParameters (p);
    e.prepare (fs, 256, nets.setup);
    e.setVoice (VoiceEngine::TargetA, voiceFor (nets, 185.0, 4)); // about half an octave away
    int changes = 0;
    double last = 0.0;
    const auto steps = [&e] {
        const auto& s = e.telemetry().frame;
        return s.sourceF0 > 0.0 && s.targetF0 > 0.0 ? 12.0 * std::log2 (s.targetF0 / s.sourceF0) : 100.0;
    };
    (void) run (e, x, x, 256, [&] (int b) {
        const double now = steps();
        if (now > 99.0)
            return;
        CHECK (std::abs (now - 12.0 * std::round (now / 12.0)) < 0.02);
        if (b * 256 > (int) (4.1 * fs) && std::abs (now - last) > 0.5)
            ++changes;
        last = now;
    });
    CHECK (changes == 0);
    const auto frame = e.telemetry().frame;
    CHECK (frame.heardSinging);
    // The next start knows it from the first note on.
    const double learnt = frame.learnt;
    e.reset();
    const std::vector<float> beginning (x.begin(), x.begin() + 24000);
    (void) run (e, beginning, beginning, 256, nothing);
    CHECK (e.telemetry().frame.learnt > learnt);
    CHECK (e.telemetry().frame.singing);
    CHECK (std::abs (steps() - last) < 0.02);
}
