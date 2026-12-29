#include "DSP/Engine/Conversion.h"
#include "DSP/Engine/Pipeline.h"
#include "Support/AllocationCounter.h"
#include "Support/Networks.h"

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <cmath>

using namespace zygote::voice;
using namespace zygote::test;

namespace
{
std::shared_ptr<const VoiceModel> voiceOf (std::shared_ptr<const CoreNet> core, std::shared_ptr<const ListenerNet> ear, const std::vector<float>& x, double fs)
{
    ReferenceTake take;
    analyseRecording (x.data(), (int) x.size(), fs, {}, take.track);
    VoiceNormal n;
    CHECK (normalOf ({ &take.track }, n));
    take.content = listen (ear, take.track, n.top);
    std::string error;
    auto v = buildVoice (core, { take }, 1.0, error);
    INFO (error);
    CHECK (v != nullptr);
    return v;
}

struct Output
{
    std::vector<float> partials, rest;
};
Output run (Pipeline& p, const std::vector<float>& x, const std::vector<int>& blocks)
{
    Output o;
    o.partials.assign (x.size(), 0.0f);
    o.rest.assign (x.size(), 0.0f);
    std::vector<float> a (x.size()), b (x.size());
    int at = 0;
    for (std::size_t i = 0; at < (int) x.size(); ++i)
    {
        const int n = std::min (blocks[i % blocks.size()], (int) x.size() - at);
        float* partials[2] { o.partials.data() + at, a.data() };
        float* rest[2] { o.rest.data() + at, b.data() };
        p.process (x.data() + at, partials, rest, n);
        at += n;
    }
    return o;
}
} // namespace

TEST_CASE ("Without a voice the pipeline is a delay, whatever the block size", "[pipeline]")
{
    const double fs = GENERATE (44100.0, 48000.0, 96000.0);
    QualitySetup s;
    s.listener = randomListener();
    s.core = randomCore();
    Pipeline p;
    p.prepare (fs, s);
    const auto x = singer (fs, 1.6, 150.0);
    for (const auto& blocks : { std::vector<int> { 512 }, std::vector<int> { 1, 64, 37, 1024, 333 } })
    {
        p.reset();
        const auto y = run (p, x, blocks);
        double worst = 0.0;
        for (int i = p.latency(); i < (int) x.size(); ++i)
            worst = std::max (worst, (double) std::abs (y.partials[(std::size_t) i] + y.rest[(std::size_t) i] - x[(std::size_t) (i - p.latency())]));
        INFO ("fs " << fs << ", latency " << 1000.0 * p.latency() / fs << " ms");
        CHECK (worst < 3.0e-5);
    }
}

TEST_CASE ("A conversion does not depend on the block size and does not allocate", "[pipeline][rt]")
{
    const double fs = 48000.0;
    QualitySetup s;
    s.listener = randomListener();
    s.core = randomCore();
    Pipeline p;
    p.prepare (fs, s);
    const auto v = voiceOf (s.core, s.listener, singer (fs, 3.0, 230.0, 3, 1.18), fs);
    p.settings.lane[0].voice = v.get();
    p.settings.lane[0].on = true;
    p.settings.lane[1].voice = v.get();
    p.settings.lane[1].on = true;
    p.settings.lane[1].extra = -12.0;
    const auto x = singer (fs, 1.6, 130.0);
    p.reset();
    const auto a = run (p, x, { 512 });
    p.forgetSource(); // a reset alone keeps what was learnt about the voice
    p.reset();
    Output b;
    {
        std::vector<float> spare (x.size());
        b.partials.assign (x.size(), 0.0f);
        b.rest.assign (x.size(), 0.0f);
        const ScopedAllocationCounter count;
        int at = 0;
        const int blocks[] = { 17, 480, 1, 96, 1000 };
        for (int i = 0; at < (int) x.size(); ++i)
        {
            const int n = std::min (blocks[i % 5], (int) x.size() - at);
            float* partials[2] { b.partials.data() + at, spare.data() };
            float* rest[2] { b.rest.data() + at, spare.data() };
            p.process (x.data() + at, partials, rest, n);
            at += n;
        }
        CHECK (count.allocations() == 0);
    }
    double worst = 0.0, power = 0.0, change = 0.0;
    for (std::size_t i = 0; i < x.size(); ++i)
    {
        worst = std::max (worst, (double) std::abs (a.partials[i] - b.partials[i]) + std::abs (a.rest[i] - b.rest[i]));
        power += (double) a.partials[i] * a.partials[i];
        if ((int) i >= p.latency())
            change += std::pow (a.partials[i] + a.rest[i] - x[i - (std::size_t) p.latency()], 2.0);
    }
    CHECK (worst == 0.0);
    CHECK (power > 0.0);
    CHECK (change > 0.1 * power); // it does convert
}

TEST_CASE ("Streaming gives the answers of the offline chain", "[pipeline]")
{
    // The analysis differs near the ends of voiced stretches (the stream cannot look over a pause), so the bulk is compared.
    const double fs = 48000.0;
    QualitySetup s;
    s.listener = randomListener();
    s.core = randomCore();
    s.pitchLookahead = 16;
    Pipeline p;
    p.prepare (fs, s);
    const auto v = voiceOf (s.core, s.listener, singer (fs, 3.0, 230.0, 3, 1.18), fs);
    const auto x = singer (fs, 2.0, 130.0);
    ReferenceTake source;
    TrackSettings t;
    t.lowestHz = 70.0;
    analyseRecording (x.data(), (int) x.size(), fs, t, source.track);
    VoiceNormal n;
    REQUIRE (normalOf ({ &source.track }, n));
    source.content = listen (s.listener, source.track, n.top);
    const double octaves = v->normal.mu - n.mu;
    const std::vector<double> ratio ((std::size_t) source.track.frames(), std::exp2 (octaves));
    const auto want = askVoice (*v, source, n, ratio);

    p.settings.lane[0].voice = v.get();
    p.settings.lane[0].on = true;
    const KnownSource known { n, false };
    p.settings.profile = &known;
    p.settings.parameters.set (Param::Articulation, 0.0);
    p.settings.parameters.set (Param::Stability, 0.0);
    p.settings.parameters.set (Param::Material, 1.0);
    std::vector<float> pa (64), ra (64), pb (64), rb (64), errors;
    std::int64_t last = -1;
    for (int at = 0; at + 64 <= (int) x.size(); at += 64)
    {
        float* partials[2] { pa.data(), pb.data() };
        float* rest[2] { ra.data(), rb.data() };
        p.process (x.data() + at, partials, rest, 64);
        const auto& st = p.state();
        if (st.frame == last || st.frame < 0 || st.frame >= source.track.frames())
            continue;
        last = st.frame;
        const auto k = (std::size_t) last;
        if (st.sourceF0 <= 0.0 || source.track.f0[k] <= 0.0f || source.track.loudness[k] < n.top - 20.0)
            continue;
        for (int b = 5; b < 60; ++b)
            errors.push_back (std::abs (st.target.harmonic[(std::size_t) b] - (want.envelope[k][(std::size_t) b] + source.track.loudness[k])));
    }
    REQUIRE (errors.size() > 1000);
    std::sort (errors.begin(), errors.end());
    INFO ("median " << errors[errors.size() / 2] << " dB, 90 % " << errors[errors.size() * 9 / 10]);
    CHECK (errors[errors.size() / 2] < 0.3f);
    CHECK (errors[errors.size() * 9 / 10] < 2.0f);
}
