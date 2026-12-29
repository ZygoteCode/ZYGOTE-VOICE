// One test for every defect that the independent review of December 24, 2026 found, so that none of them comes back.
#include "DSP/Engine/Conversion.h"
#include "DSP/Engine/OfflineRender.h"
#include "DSP/Engine/VoiceEngine.h"
#include "Support/AllocationCounter.h"
#include "Support/Networks.h"
#include "Support/Signals.h"

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <cmath>
#include <memory>
#include <random>

using namespace zygote::voice;
using namespace zygote::test;

namespace
{
constexpr double fs = 48000.0;

std::array<QualitySetup, (std::size_t) kNumQualities> setups()
{
    std::array<QualitySetup, (std::size_t) kNumQualities> s;
    const std::vector<int> ear[] = { { 1, 1 }, { 2, 2 }, { 3, 3 } }, heart[] = { { 0, 0 }, { 3, 3 }, { 3, 3 } };
    const double lowest[] = { 75.0, 65.0, 60.0 }, reach[] = { 0.006, 0.015, 0.03 };
    for (std::size_t q = 0; q < s.size(); ++q)
    {
        s[q].listener = randomListener (ear[q], 5);
        s[q].core = randomCore (heart[q], (unsigned) (6 + q));
        s[q].pitchLookahead = (int) q * 6;
        s[q].lowestHz = lowest[q];
        s[q].slopeReach = reach[q];
        s[q].quick = q == 0;
    }
    return s;
}

std::shared_ptr<const VoiceSet> voiceFor (const std::array<QualitySetup, (std::size_t) kNumQualities>& s, double pitch)
{
    const auto x = singer (fs, 2.5, pitch, 4, 1.15);
    auto set = std::make_shared<VoiceSet>();
    ReferenceTake take;
    analyseRecording (x.data(), (int) x.size(), fs, {}, take.track);
    VoiceNormal n;
    REQUIRE (normalOf ({ &take.track }, n));
    std::string error;
    for (std::size_t q = 0; q < s.size(); ++q)
    {
        take.content = listen (s[q].listener, take.track, n.top);
        set->model[q] = buildVoice (s[q].core, { take }, 1.0, error);
        REQUIRE (set->model[q] != nullptr);
    }
    return set;
}

/** Everything above 9 kHz, in dB: where a click shows on a dark signal. */
double highs (const std::vector<float>& x, std::size_t from, std::size_t to)
{
    double e = 1.0e-30, a = 0.0, b = 0.0, c = 0.0;
    for (std::size_t i = from; i < to; ++i) // third difference: 18 dB per octave
    {
        const double x0 = x[i], d1 = x0 - a, d2 = d1 - b, d3 = d2 - c;
        a = x0;
        b = d1;
        c = d2;
        if (i > from + 4)
            e = std::max (e, d3 * d3);
    }
    return 10.0 * std::log10 (e);
}

template <typename Between>
std::vector<float> play (VoiceEngine& e, const std::vector<float>& x, int block, Between&& between)
{
    auto y = x;
    for (int at = 0, b = 0; at + block <= (int) x.size(); at += block, ++b)
    {
        between (b);
        float* io[] { y.data() + at };
        e.process (io, 1, block);
    }
    return y;
}
} // namespace

TEST_CASE ("Low notes, high rates and low ones pass through every quality untouched", "[review][pipeline]")
{
    const auto s = setups();
    const double rate = GENERATE (32000.0, 44100.0, 48000.0, 192000.0);
    const double pitch = rate == 48000.0 ? GENERATE (76.0, 95.0, 150.0) : 82.0;
    const auto x = singer (rate, 1.3, pitch);
    for (int q = 0; q < kNumQualities; ++q)
    {
        auto one = s[(std::size_t) q];
        if (rate == 32000.0)
            one.listener = nullptr; // and without networks
        Pipeline p;
        p.prepare (rate, one);
        p.settings.lane[0].on = true;
        std::vector<float> a (x.size()), b (x.size());
        for (std::size_t at = 0; at < x.size(); at += 97)
        {
            float* pa[2] { a.data() + at, nullptr };
            float* pb[2] { b.data() + at, nullptr };
            p.process (x.data() + at, pa, pb, (int) std::min<std::size_t> (97, x.size() - at));
        }
        double worst = 0.0;
        for (std::size_t i = (std::size_t) p.latency(); i < x.size(); ++i)
            worst = std::max (worst, (double) std::abs (a[i] + b[i] - x[i - (std::size_t) p.latency()]));
        INFO ("quality " << q << ", " << rate << " Hz, pitch " << pitch << ", latency " << 1000.0 * p.latency() / rate << " ms");
        CHECK (worst < 3.0e-5);
    }
}

TEST_CASE ("The source as its own answer changes nothing, however quiet its highs are", "[review][map]")
{
    const auto x = singer (fs, 1.5, 140.0);
    Track t;
    analyseRecording (x.data(), (int) x.size(), fs, {}, t);
    VoiceNormal n;
    REQUIRE (normalOf ({ &t }, n));
    EnvelopeMap map;
    map.reset();
    MapSettings s;
    s.stability = 0.0;
    Envelope out;
    double worst = 0.0;
    for (std::size_t i = 0; i < t.envelope.size(); ++i)
    {
        auto e = t.envelope[i];
        for (std::size_t b = 60; b < (std::size_t) kBands; ++b)
            e.noise[b] = -138.0f; // darker than any floor
        const float l = loudnessOf (e, t.f0[i]);
        std::array<float, (std::size_t) kEnvelope> answer;
        relative (e, l, answer); // the best that a network can say
        map.map (e, l, n.top, t.f0[i] > 0.0f, answer, 1.0f, t.f0[i], s, out);
        for (std::size_t b = 0; b < (std::size_t) kBands; ++b)
            worst = std::max ({ worst, (double) std::abs (out.noise[b] - e.noise[b]), t.f0[i] > 0.0f && e.harmonic[b] - l > kFloor ? (double) std::abs (out.harmonic[b] - e.harmonic[b]) : 0.0 });
    }
    CHECK (worst < 0.05);
}

TEST_CASE ("An onset is not coloured by what the network says about silence", "[review][map]")
{
    MapSettings s;
    s.stability = 0.0;
    s.articulation = 0.3;
    Envelope quiet, loud, out;
    quiet.harmonic.fill (-120.0f);
    quiet.noise.fill (-70.0f);
    loud.harmonic.fill (-40.0f);
    loud.noise.fill (-90.0f);
    std::array<float, (std::size_t) kEnvelope> answer;
    std::array<double, 2> clear {};
    for (const int k : { 0, 1 })
    {
        EnvelopeMap map;
        map.reset();
        const float untrained = k == 0 ? -20.0f : -75.0f;
        for (int i = 0; i < 40; ++i)
        {
            answer.fill (-45.0f);
            std::fill_n (answer.begin(), kBands, untrained);
            map.map (quiet, loudnessOf (quiet, 0.0), -20.0, false, answer, 1.0f, 0.0, s, out);
        }
        std::fill_n (answer.begin(), kBands, -25.0f);
        std::fill_n (answer.begin() + kBands, kBands, -70.0f);
        map.map (loud, loudnessOf (loud, 150.0), -20.0, true, answer, 1.0f, 150.0, s, out);
        clear[(std::size_t) k] = out.harmonic[30] - out.noise[30];
    }
    CHECK (std::abs (clear[0] - clear[1]) < 0.01);
}

TEST_CASE ("Vibrato can be taken out and doubled, and the slope goes along", "[review][pitch]")
{
    // 30 frames of a held note with a vibrato of 5.5 Hz, as much of the future as Balanced and High know.
    for (const int future : { 14, 15 })
        for (const double amount : { 0.0, 2.0 })
        {
            MapSettings s;
            s.singing = true;
            s.vibrato = amount;
            double top = 0.0;
            for (int t = 40; t < 80; ++t)
            {
                std::vector<double> x;
                int middle = 0;
                for (int i = t - PitchMap::kReach; i <= t + std::min (future, (int) PitchMap::kReach); ++i)
                {
                    if (i == t)
                        middle = (int) x.size();
                    x.push_back (7.5 + 0.05 * std::sin (6.28318530718 * 5.5 * i * kFrameSeconds));
                }
                top = std::max (top, std::abs (PitchMap::map (x.data(), middle, (int) x.size(), s, {}, {}, 0.0) - 7.5));
            }
            INFO ("future " << future << ", vibrato " << amount << ": " << top / 0.05);
            CHECK (std::abs (top / 0.05 - amount) < 0.13);
        }
}

TEST_CASE ("The second lane comes and goes without a click and never lets the source through", "[review][engine]")
{
    const auto nets = setups();
    const auto voice = voiceFor (nets, 220.0);
    const auto x = singer (fs, 3.0, 110.0);
    const int quality = GENERATE (0, 1);
    std::vector<float> y[2];
    for (const int k : { 0, 1 })
    {
        VoiceEngine e;
        ParamSet p;
        p.set (Param::Quality, quality);
        p.set (Param::LayerLevel, 0);
        e.setParameters (p);
        e.prepare (fs, 256, nets);
        e.setVoice (VoiceEngine::TargetA, voice);
        y[k] = play (e, x, 64, [&] (int b) {
            if (k == 1 && (b == 800 || b == 1500))
            {
                p.set (Param::LayerOn, b == 800 ? 1 : 0);
                e.setParameters (p);
            }
        });
    }
    // The difference is the lane alone. Where it begins it must be the converted voice, which has nothing of the source's level at
    // its first partials, and it must neither begin nor end with a step.
    std::vector<float> lane (x.size());
    for (std::size_t i = 0; i < lane.size(); ++i)
        lane[i] = y[1][i] - y[0][i];
    const std::size_t on = 800 * 64, off = 1500 * 64;
    double before = 0.0, during = 0.0, after = 0.0;
    for (std::size_t i = 0; i < lane.size(); ++i)
    {
        const double v = (double) lane[i] * lane[i];
        (i < on ? before : (i < off + 9600 ? during : after)) += v;
    }
    CHECK (before == 0.0);
    CHECK (during > 1.0e-3);
    CHECK (after < 1.0e-6 * during);
    const double usual = highs (lane, on + 9600, on + 19200); // within one syllable: the consonants between them are louder up there
    CHECK (highs (lane, on, on + 9600) < usual + 3.0);
    CHECK (highs (lane, off + 4800, off + 9600) < usual - 25.0); // the level has fallen away by then, and nothing cuts it off
    CHECK (highs (lane, off + 9600, lane.size()) < usual - 50.0);
}

TEST_CASE ("The quality changes behind a bypass without a click", "[review][engine]")
{
    const auto nets = setups();
    VoiceEngine e;
    ParamSet p;
    p.set (Param::Quality, 0);
    p.set (Param::Bypass, 1);
    e.setParameters (p);
    e.prepare (fs, 256, nets);
    e.setVoice (VoiceEngine::TargetA, voiceFor (nets, 220.0));
    const auto x = sine ((int) (2.5 * fs), 200.0, fs, 0.4f);
    const bool cleaned = GENERATE (true, false);
    std::size_t allocations = 0;
    auto y = x;
    for (int at = 0, b = 0; at + 128 <= (int) x.size(); at += 128, ++b)
    {
        if (b == 200 || b == 600)
        {
            p.set (Param::Quality, b == 200 ? 2 : 0);
            e.setParameters (p);
        }
        float* io[] { y.data() + at };
        {
            const ScopedAllocationCounter count;
            e.process (io, 1, 128);
            allocations += count.allocations();
        }
        if (cleaned)
            e.collect();
    }
    CHECK (allocations == 0);
    CHECK (e.latency() == e.latencyOf (Quality::Live));
    CHECK (highs (y, 12000, y.size() / 128 * 128) < -75.0); // the sine itself: -83 dB
}

TEST_CASE ("Texture works at an unchanged pitch, and not without a conversion", "[review][synthesis]")
{
    const auto nets = setups();
    const auto voice = voiceFor (nets, 140.0);
    const auto x = singer (fs, 1.2, 140.0);
    for (const int similarity : { 100, 0 })
    {
        std::vector<float> y[2];
        for (const int k : { 0, 1 })
        {
            VoiceEngine e;
            ParamSet p;
            p.set (Param::Quality, 0);
            p.set (Param::PitchMode, 2);
            p.set (Param::Similarity, similarity);
            p.set (Param::Texture, 100 * k);
            e.setParameters (p);
            e.prepare (fs, 256, nets);
            e.setVoice (VoiceEngine::TargetA, voice);
            y[k] = play (e, x, 256, [] (int) {});
        }
        double d = 0.0, all = 0.0;
        for (std::size_t i = 24000; i < x.size(); ++i)
        {
            d += std::pow (y[0][i] - y[1][i], 2.0);
            all += (double) y[1][i] * y[1][i];
        }
        if (similarity == 100)
            CHECK (d > 1.0e-4 * all);
        else
            CHECK (d == 0.0);
    }
}

TEST_CASE ("A second run is the first run", "[review][engine]")
{
    const auto nets = setups();
    VoiceEngine e;
    ParamSet p;
    p.set (Param::Quality, 0);
    p.set (Param::LayerOn, 1);
    e.setParameters (p);
    e.prepare (fs, 256, nets);
    const auto x = singer (fs, 1.2, 140.0);
    Track t;
    analyseRecording (x.data(), (int) x.size(), fs, {}, t);
    KnownSource known;
    REQUIRE (knowSource (t, known));
    e.setProfile (&known);
    e.setVoice (VoiceEngine::TargetA, voiceFor (nets, 220.0));
    const auto a = play (e, x, 256, [] (int) {});
    e.reset();
    const auto b = play (e, x, 256, [] (int) {});
    CHECK (a == b);
}

TEST_CASE ("Loudness match and overload do not depend on the blocks of the host", "[review][engine]")
{
    const auto nets = setups();
    const auto voice = voiceFor (nets, 220.0);
    auto x = singer (fs, 1.5, 140.0);
    x[30000] = 3.0e38f;
    std::vector<float> y[2];
    for (const int k : { 0, 1 })
    {
        VoiceEngine e;
        ParamSet p;
        p.set (Param::Quality, 0);
        p.set (Param::GainMatch, 1);
        p.set (Param::OutputGain, 6);
        e.setParameters (p);
        e.prepare (fs, 512, nets);
        e.setVoice (VoiceEngine::TargetA, voice);
        y[k] = play (e, x, k == 0 ? 32 : 480, [] (int) {});
    }
    double worst = 0.0;
    bool finite = true;
    for (std::size_t i = 0; i < 71000; ++i)
    {
        worst = std::max (worst, (double) std::abs (y[0][i] - y[1][i]));
        finite = finite && std::isfinite (y[0][i]);
    }
    CHECK (finite);
    CHECK (worst < 1.0e-4);
}

TEST_CASE ("Sung vowels are no codec, and a codec is", "[review][identity]")
{
    // A dark vowel with steep slopes and a quiet but real background, and the same behind a converter that leaves nothing above 9 kHz.
    std::vector<float> x ((std::size_t) (3.0 * fs));
    double phase = 0.0;
    for (std::size_t i = 0; i < x.size(); ++i)
    {
        phase += 300.0 / fs;
        double s = 0.0;
        for (int h = 1; h < 40; ++h)
            s += std::pow (10.0, -0.05 * (h < 5 ? 2.0 * h : 34.0 + 0.6 * h)) * std::cos (kTwoPi * h * phase);
        x[i] = (float) (0.1 * s);
    }
    const auto hiss = gaussian ((int) x.size(), 3, 3.0e-5f);
    for (std::size_t i = 0; i < x.size(); ++i)
        x[i] += hiss[i];
    const auto dull = lowPassed (x, 9000.0, fs);
    std::string error;
    const auto core = randomCore();
    int bands[2] {};
    for (const int k : { 0, 1 })
    {
        ReferenceTake take;
        const auto& y = k == 0 ? x : dull;
        analyseRecording (y.data(), (int) y.size(), fs, {}, take.track);
        take.content.resize ((std::size_t) take.track.frames());
        const auto v = buildVoice (core, { take }, 1.0, error);
        REQUIRE (v != nullptr);
        for (int b = 0; b < kBands; ++b)
            bands[k] += v->seen[(std::size_t) b] != 0.0f ? 1 : 0;
    }
    CHECK (bands[0] == kBands);
    CHECK (bands[1] < kBands - 5);
    CHECK (bands[1] > 55);
}

TEST_CASE ("A voice with enough material is tested on what it has not heard", "[identity]")
{
    // Random networks: the features are of no use for speech, but the arithmetic must hold.
    const auto core = randomCore();
    const auto ear = randomListener();
    std::vector<ReferenceTake> takes (1);
    const auto x = singer (fs, 60.0, 170.0, 5);
    analyseRecording (x.data(), (int) x.size(), fs, {}, takes[0].track);
    VoiceNormal n;
    REQUIRE (normalOf ({ &takes[0].track }, n));
    takes[0].content = listen (ear, takes[0].track, n.top);
    std::string error;
    FitReport r;
    const auto v = buildVoice (core, takes, 1.0, error, {}, &r);
    REQUIRE (v != nullptr);
    CHECK (r.measured);
    CHECK (r.heldOut < 0.7 * r.common); // this singer repeats itself: what is kept back is well told
    CHECK (r.heldOut > 0.05);
    CHECK (std::abs (r.doubling) < 0.3 * r.common);
    // Without a report the voice is the one that is fitted to everything with the usual strictness.
    const auto w = buildVoice (core, takes, r.holdHarmonic, error);
    REQUIRE (w != nullptr);
    double worst = 0.0;
    for (std::size_t i = 0; i < w->matrix.size() / 2; ++i)
        worst = std::max (worst, (double) std::abs (w->matrix[i] - v->matrix[i]));
    CHECK (worst < 1.0e-3);
}

TEST_CASE ("The transport widens the answers of a voice around its mean and nothing else", "[identity]")
{
    ReferenceTake take;
    const auto x = singer (44100.0, 12.0, 180.0, 4);
    analyseRecording (x.data(), (int) x.size(), 44100.0, {}, take.track);
    VoiceNormal n;
    REQUIRE (normalOf ({ &take.track }, n));
    take.content = listen (randomListener(), take.track, n.top);
    const auto voice = [&] (float transport) {
        std::string error;
        const auto f = coreFile (48, 24, { 1, 0 }, 1, false, { transport, transport > 0.0f ? std::vector<float> { 1.0f } : std::vector<float> {} });
        const auto core = CoreNet::read (f.data(), f.size(), error);
        INFO (error);
        REQUIRE (core != nullptr);
        const auto v = buildVoice (core, { take }, 1.0, error);
        REQUIRE (v != nullptr);
        return v;
    };
    const auto plain = voice (0.0f), same = voice (1.0f), twice = voice (2.0f);
    const int m = plain->core->featureCount;
    std::mt19937 rng (3);
    std::normal_distribution<float> g;
    std::vector<double> centre ((std::size_t) kEnvelope, 0.0);
    for (int trial = 0; trial < 20; ++trial)
    {
        std::vector<float> phi ((std::size_t) m);
        for (auto& p : phi)
            p = g (rng);
        double worst = 0.0;
        for (int b = 0; b < kEnvelope; ++b)
        {
            const auto say = [&] (const VoiceModel& v) {
                double y = v.matrix[(std::size_t) (b * (m + 1) + m)];
                for (int i = 0; i < m; ++i)
                    y += v.matrix[(std::size_t) (b * (m + 1) + i)] * phi[(std::size_t) i];
                return y;
            };
            const double a = say (*plain), c = 2.0 * a - say (*twice); // y -> c + 2 (y - c)
            worst = std::max (worst, std::abs (say (*same) - a));
            if (trial == 0)
                centre[(std::size_t) b] = c;
            else
                worst = std::max (worst, std::abs (c - centre[(std::size_t) b]));
        }
        CHECK (worst < 2.0e-3);
    }
    // The centre is what the voice does on average where it is heard.
    double off = 0.0, weight = 0.0;
    std::vector<double> mean ((std::size_t) kBands, 0.0);
    for (std::size_t i = 0; i < take.track.f0.size(); ++i)
    {
        const double w = audibilityOf (take.track.loudness[i], n.top, take.track.f0[i] > 0.0).harmonic;
        std::array<float, (std::size_t) kEnvelope> e;
        relative (take.track.envelope[i], take.track.loudness[i], e);
        for (std::size_t b = 0; b < mean.size(); ++b)
            mean[b] += w * e[b];
        weight += w;
    }
    for (std::size_t b = 0; b < mean.size(); ++b)
        off = std::max (off, std::abs (mean[b] / weight - centre[b]));
    CHECK (off < 5.0e-3);
}

TEST_CASE ("A voice remembers single sounds of its reference", "[identity]")
{
    ReferenceTake take;
    const auto x = singer (44100.0, 14.0, 180.0, 4);
    analyseRecording (x.data(), (int) x.size(), 44100.0, {}, take.track);
    VoiceNormal n;
    REQUIRE (normalOf ({ &take.track }, n));
    take.content = listen (randomListener(), take.track, n.top);
    double spread = 0.0; // the contents of a random network lie close together: here a sound is alike within a tenth of their spread
    for (std::size_t c = 0; c < (std::size_t) kContent; ++c)
    {
        double sum = 0.0, square = 0.0;
        for (const auto& v : take.content)
        {
            sum += v[c];
            square += (double) v[c] * v[c];
        }
        spread += square / (double) take.content.size() - std::pow (sum / (double) take.content.size(), 2.0);
    }
    const std::vector<double> ratio ((std::size_t) take.track.frames(), 1.0);
    double errors[2] {};
    std::shared_ptr<const VoiceModel> voices[2];
    for (int k = 0; k < 2; ++k)
    {
        std::string error;
        const auto f = coreFile (48, 24, { 1, 0 }, 1, false, { 1.0f, { 1.0f }, k * 3000, std::max (100, (int) (100.0 * std::sqrt (spread))) });
        const auto core = CoreNet::read (f.data(), f.size(), error);
        REQUIRE (core != nullptr);
        const auto v = voices[k] = buildVoice (core, { take }, 1.0, error);
        REQUIRE (v != nullptr);
        CHECK ((k == 1) == (v->memory.count > 300));
        const auto a = askVoice (*v, take, n, ratio);
        double weight = 0.0;
        for (std::size_t i = 0; i < a.envelope.size(); ++i)
        {
            const double w = audibilityOf (take.track.loudness[i], n.top, take.track.f0[i] > 0.0).harmonic;
            std::array<float, (std::size_t) kEnvelope> e;
            relative (take.track.envelope[i], take.track.loudness[i], e);
            for (std::size_t b = 0; b < (std::size_t) kBands; ++b)
                errors[k] += w * std::pow (e[b] - a.envelope[i][b], 2.0);
            weight += w * kBands;
        }
        errors[k] = std::sqrt (errors[k] / weight);
    }
    INFO (errors[0] << " dB without, " << errors[1] << " dB with the memory");
    CHECK (errors[1] < 0.8 * errors[0]);
    // Nothing is remembered of a sound that was never made, and nothing is said about it.
    std::array<float, (std::size_t) kContent> strange;
    strange.fill (7.0f);
    std::array<float, (std::size_t) kEnvelope> y {};
    voices[1]->memory.recall (strange.data(), 3.0f, 0.5f, 1.0f, y.data());
    CHECK (std::all_of (y.begin(), y.end(), [] (float v) { return std::abs (v) < 1.0e-6f; }));
}

TEST_CASE ("The memory in bytes says what the formula says", "[identity]")
{
    std::mt19937 rng (5);
    std::normal_distribution<float> g;
    const int count = 700; // more than one block
    std::vector<std::array<float, (std::size_t) kContent>> keys ((std::size_t) count);
    std::vector<float> back ((std::size_t) (count * kEnvelope));
    for (auto& k : keys)
        for (auto& v : k)
            v = VoiceMemory::step (g (rng));
    for (auto& v : back)
        v = g (rng);
    VoiceMemory memory;
    memory.store (keys, std::vector<std::int8_t> ((std::size_t) count, 127), back);
    CHECK (memory.blocks() == 2);
    double worst = 0.0;
    for (int trial = 0; trial < 5; ++trial)
    {
        auto c = keys[(std::size_t) (97 * trial)];
        for (auto& v : c)
            v += 0.4f * g (rng);
        std::array<float, (std::size_t) kEnvelope> y {};
        memory.recall (c.data(), 2.0f, 9.0f, 0.5f, y.data());
        std::array<double, (std::size_t) kEnvelope> want {};
        for (std::size_t i = 0; i < keys.size(); ++i)
        {
            double d = 0.0;
            for (std::size_t k = 0; k < c.size(); ++k)
                d += std::pow (keys[i][k] - VoiceMemory::step (c[k]), 2.0);
            for (std::size_t b = 0; b < want.size(); ++b)
                want[b] += 0.5 * 2.0 * std::exp (-0.5 * d / 81.0) * back[i * (std::size_t) kEnvelope + b];
        }
        for (std::size_t b = 0; b < want.size(); ++b)
            worst = std::max (worst, std::abs (want[b] - y[b]));
    }
    CHECK (worst < 1.0e-3); // the sums reach several units
    // The way to the neighbours: a key stays where it is (the others are five hundred times as far away); a sound that is not there, or is one of
    // another kind, goes 700 / (700 + 600) of the way to its neighbours, and never to one with less than its due.
    std::vector<std::int8_t> how ((std::size_t) count, 127);
    how[5] = -127;
    memory.store (keys, how, back);
    std::array<float, (std::size_t) kContent> c;
    const auto apart = [&] (const std::array<float, (std::size_t) kContent>& a, const std::array<float, (std::size_t) kContent>& b) {
        double d = 0.0;
        for (std::size_t k = 0; k < a.size(); ++k)
            d += std::pow (a[k] - b[k], 2.0);
        return d;
    };
    memory.lean (keys[9].data(), true, 1.0f, c.data());
    CHECK (apart (c, keys[9]) < 0.01);
    memory.lean (keys[5].data(), true, 1.0f, c.data());
    CHECK (apart (c, keys[5]) > 50.0);
    memory.lean (keys[5].data(), false, 1.0f, c.data());
    CHECK (apart (c, keys[5]) < 1.0e-6); // the only one of its kind: itself
    memory.lean (keys[5].data(), true, 0.0f, c.data());
    CHECK (c == keys[5]);
}

TEST_CASE ("Movement passes every cosine through its filter and leaves alone what stands still", "[identity]")
{
    CoreNet::Finish f;
    f.taps = 3;
    for (auto& t : f.time)
        for (int k = 0; k < kBands; ++k)
            t.insert (t.end(), { 1.0f + 0.01f * (float) k, -0.01f * (float) k + 0.2f, -0.2f }); // every filter sums to one
    std::array<float, (std::size_t) kEnvelope> middle, still, y;
    std::mt19937 rng (6);
    std::normal_distribution<float> g;
    for (std::size_t b = 0; b < middle.size(); ++b)
    {
        middle[b] = -30.0f + g (rng);
        still[b] = middle[b] + 5.0f * g (rng);
    }
    Movement m;
    const auto distance = [&] { double d = 0.0; for (std::size_t b = 0; b < y.size(); ++b) d = std::max (d, (double) std::abs (y[b] - still[b])); return d; };
    for (int t = 0; t < 5; ++t)
    {
        y = still;
        m.run (f, middle.data(), y.data());
        CHECK (distance() < 2.0e-4);
    }
    // One frame moves by one cosine: it comes back with the taps of that cosine.
    const int k = 30;
    const auto& table = bandCosines();
    for (int t = 0; t < 4; ++t)
    {
        y = still;
        if (t == 0)
            for (int b = 0; b < kBands; ++b)
                y[(std::size_t) b] += table.there[(std::size_t) (k * kBands + b)];
        m.run (f, middle.data(), y.data());
        double along = 0.0;
        for (int b = 0; b < kBands; ++b)
            along += (y[(std::size_t) b] - still[(std::size_t) b]) * table.there[(std::size_t) (k * kBands + b)];
        const double want = t < 3 ? f.time[0][(std::size_t) (3 * k + t)] : 0.0;
        CHECK (std::abs (along - want) < 1.0e-3);
    }
    m.reset();
    y = still;
    m.run (f, middle.data(), y.data());
    CHECK (distance() < 2.0e-4);
}

TEST_CASE ("Networks in steps of one byte say the same, and damaged files are refused", "[networks]")
{
    std::string error;
    std::shared_ptr<const ListenerNet> ear[2];
    std::shared_ptr<const CoreNet> heart[2];
    for (const bool compact : { false, true })
    {
        const auto l = listenerFile (320, { 1, 1, 0 }, 2, compact), c = coreFile (256, 160, { 1, 0 }, 3, compact);
        ear[compact] = ListenerNet::read (l.data(), l.size(), error);
        INFO (error);
        REQUIRE (ear[compact] != nullptr);
        heart[compact] = CoreNet::read (c.data(), c.size(), error);
        INFO (error);
        REQUIRE (heart[compact] != nullptr);
        for (std::size_t at = 0; at < l.size(); at += l.size() / 37 + 1)
        {
            auto bad = l;
            bad[at] = (char) (bad[at] ^ 0x15);
            CHECK (ListenerNet::read (bad.data(), bad.size(), error) == nullptr);
            CHECK (ListenerNet::read (l.data(), at, error) == nullptr);
        }
        CHECK (ListenerNet::read (c.data(), c.size(), error) == nullptr);
    }
    FrameStream a, b;
    a.prepare (ear[0]);
    b.prepare (ear[1]);
    std::array<float, (std::size_t) ListenerNet::kInput> x {};
    std::array<float, (std::size_t) kContent> ya {}, yb {};
    std::mt19937 rng (4);
    std::normal_distribution<float> g;
    double d = 0.0, all = 0.0;
    for (int t = 0; t < 40; ++t)
    {
        for (auto& v : x)
            v = g (rng);
        if (a.push (x.data(), ya.data()) < 0 || b.push (x.data(), yb.data()) < 0)
            continue;
        for (std::size_t i = 0; i < ya.size(); ++i)
        {
            d += std::pow (ya[i] - yb[i], 2.0);
            all += (double) ya[i] * ya[i];
        }
    }
    CHECK (all > 1.0);
    CHECK (std::sqrt (d / all) < 0.08);
}
