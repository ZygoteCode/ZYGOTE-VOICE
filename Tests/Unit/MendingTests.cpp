#include "DSP/Engine/Restorer.h"
#include "DSP/Engine/VoiceEngine.h"
#include "DSP/Representation/PlainSpectrum.h"
#include "Support/AllocationCounter.h"
#include "Support/Networks.h"

#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <numbers>

using namespace zygote::voice;
using namespace zygote::test;

namespace
{
constexpr auto K = (std::size_t) kBands;
using Curve = std::array<float, (std::size_t) kEnvelope>;

/** A frame of a voice as loud as the loud ones of an imaginary recording (-20 dB), with the average colour of a studio and this much more in some bands. */
Envelope studioFrame (double f0, float more = 0.0f, double from = 0.0, double to = 0.0)
{
    const auto c = studioColour (std::log2 (150.0), false);
    Envelope e;
    e.clear();
    for (std::size_t b = 0; b < K; ++b)
    {
        const double hz = bandAxis().centre[b];
        const float x = -20.0f + (hz >= from && hz <= to ? more : 0.0f);
        e.harmonic[b] = f0 > 0.0 ? c.mean[0][b] + x : kFloorDb;
        e.noise[b] = c.mean[f0 > 0.0 ? 1 : 2][b] + x;
    }
    return e;
}
double farthest (const Envelope& a, const Envelope& b)
{
    double d = 0.0;
    for (std::size_t i = 0; i < K; ++i)
        d = std::max ({ d, (double) std::abs (a.harmonic[i] - b.harmonic[i]), (double) std::abs (a.noise[i] - b.noise[i]) });
    return d;
}
Restorer::Frame frameOf (const Envelope& e, double f0) { return { f0, loudnessOf (e, f0), -20.0, std::log2 (150.0), false }; }

std::array<QualitySetup, (std::size_t) kNumQualities> setups (std::shared_ptr<const MenderNet> mender)
{
    std::array<QualitySetup, (std::size_t) kNumQualities> s;
    const std::vector<int> ears[] = { { 1, 0 }, { 2, 1 }, { 3, 3 } }, hearts[] = { { 0, 0 }, { 1, 1 }, { 3, 2 } };
    for (std::size_t q = 0; q < s.size(); ++q)
    {
        s[q].listener = randomListener (ears[q]);
        s[q].core = randomCore (hearts[q], (unsigned) (6 + q));
        s[q].mender = mender;
        s[q].pitchLookahead = q == 0 ? 0 : 4;
        s[q].quick = q == 0;
    }
    return s;
}
} // namespace

TEST_CASE ("The third spectrum follows from the other two", "[mending]")
{
    constexpr double fs = 44100.0;
    const auto x = singer (fs, 2.0, 140.0);
    RepAnalyzer rep;
    rep.prepare (fs);
    double sum = 0.0;
    int count = 0;
    for (int at = 12000; at < 60000; at += 512)
    {
        const double t = at / fs;
        const int note = (int) (t / 0.5);
        const double f = 140.0 * std::exp2 (((note * 5) % 12) / 24.0 + 0.03 * std::sin (6.28318530718 * 5.5 * t));
        if (const double beat = std::fmod (t, 0.5); beat < 0.1 || beat > 0.37) // the ends of a note stand still for nobody
            continue;
        Envelope e;
        rep.analyse (x.data() + at, f, 0.0, 0.0, e);
        std::array<float, K> measured, told;
        rep.plain (x.data() + at, measured);
        plainOf (e, f, told);
        for (std::size_t b = 0; b < K && bandAxis().centre[b] < 9000.0; ++b)
            if (measured[b] > -95.0f)
            {
                sum += std::pow (measured[b] - told[b], 2.0);
                ++count;
            }
    }
    REQUIRE (count > 1000);
    CHECK (std::sqrt (sum / count) < 3.0);
    // Without a pitch it is the breath alone.
    Envelope e = studioFrame (0.0);
    std::array<float, K> told;
    plainOf (e, 0.0, told);
    for (std::size_t b = 0; b < K; ++b)
        CHECK (std::abs (told[b] - e.noise[b]) < 0.01f);
}

TEST_CASE ("The picture of the damage is a mean of the loud frames that forgets", "[mending]")
{
    DamagePicture p;
    std::array<float, (std::size_t) MenderNet::kInput> out {};
    std::array<float, K> plain;
    plain.fill (-50.0f);
    const auto full = studioFrame (150.0), dull = studioFrame (150.0, -10.0f, 2000.0, 20000.0);
    auto quiet = full;
    for (std::size_t b = 0; b < K; ++b)
    {
        quiet.harmonic[b] -= 45.0f;
        quiet.noise[b] = -60.0f;
    }
    const float* mean = out.data() + MenderNet::kSeen;
    const float* spread = mean + kEnvelope;
    for (int t = 0; t < 200; ++t)
        p.see (full, plain, 150.0, 1.0, -20.0, -20.0, out.data());
    for (std::size_t b = 0; b < K; ++b)
        CHECK (std::abs (mean[b] - out[b]) < 0.01f);
    CHECK (spread[10] < 0.05f);
    constexpr std::size_t high = 50; // about 4 kHz
    const float before = mean[high];
    for (int t = 0; t < 50; ++t)
        p.see (quiet, plain, 150.0, 1.0, -65.0, -20.0, out.data()); // pauses and tails say nothing about the microphone
    CHECK (std::abs (mean[high] - before) < 0.1f);
    for (int t = 0; t < 1300; ++t) // 15 s of another microphone
        p.see (dull, plain, 150.0, 1.0, -20.0, -20.0, out.data());
    CHECK (std::abs (mean[high] - (before - 0.5f)) < 0.02f);
    p.reset();
    p.see (dull, plain, 0.0, 0.0, -120.0, -20.0, out.data()); // silence: finite numbers
    for (const float v : out)
        CHECK (std::isfinite (v));
}

TEST_CASE ("What nobody asks for does not happen", "[mending]")
{
    Restorer r;
    Curve change, doubt;
    change.fill (7.0f);
    doubt.fill (1.0f);
    Envelope out;
    for (const double f0 : { 150.0, 0.0 })
    {
        const auto e = studioFrame (f0, 11.0f, 900.0, 1800.0);
        r.reset();
        r.mend (e, frameOf (e, f0), change.data(), doubt.data(), { false }, out); // switched off
        CHECK (farthest (e, out) == 0.0);
        r.mend (e, frameOf (e, f0), change.data(), doubt.data(), { true, 0.0, 1.0, 0.0 }, out); // the recording is believed
        CHECK (farthest (e, out) < 1.0e-4);
        r.mend (e, frameOf (e, f0), nullptr, nullptr, { true, 1.0, 1.0, 0.0 }, out); // no network
        CHECK (farthest (e, out) < 1.0e-4);
        change.fill (0.0f);
        r.mend (e, frameOf (e, f0), change.data(), doubt.data(), { true, 0.5, 1.0, 0.0 }, out); // nothing is missing
        CHECK (farthest (e, out) < 1.0e-4);
        change.fill (7.0f);
    }
}

TEST_CASE ("The knob weighs the recording against the network by how sure it is", "[mending]")
{
    const auto e = studioFrame (150.0);
    Curve change {}, doubt {};
    for (std::size_t i : { std::size_t { 20 }, std::size_t { 40 } }) // two bands lack 6 dB; the network is certain of one of them
        change[i] = 6.0f;
    doubt.fill (0.0f);
    doubt[40] = 4.0f;
    float last = -1.0f;
    const auto proven = (float) (6.0 * 36.0 / (36.0 + 0.1 * std::exp (4.0))); // a colour that is asked for all the time, against a tenth of the doubt
    for (const double amount : { 0.0, 0.1, 0.25, 0.4, 0.5 })
    {
        Restorer r;
        Envelope out;
        r.mend (e, frameOf (e, 150.0), change.data(), doubt.data(), { true, amount, 1.0, 0.0 }, out);
        const float sure = out.harmonic[20] - e.harmonic[20], unsure = out.harmonic[40] - e.harmonic[40];
        CHECK (sure >= last);
        last = sure;
        if (amount > 0.0 && amount < 0.5)
        {
            CHECK (sure > unsure + 1.0f);
            const double t = 12.0 * 2.0 * amount / (1.0 - 2.0 * amount);
            CHECK (std::abs (unsure - proven * t / (t + std::exp (4.0))) < 0.3);
        }
        if (amount == 0.5)
            CHECK (std::abs (unsure - proven) < 0.3f);
    }
}

TEST_CASE ("Nothing is changed without proof, and nothing is held back where there is nothing", "[mending]")
{
    // A band that is fine, and a network that guesses around zero with less than it admits to be wrong by: the guess stays out. In the same words about
    // a band that is not there, it is all there is.
    Restorer r;
    Curve change {}, doubt;
    doubt.fill ((float) std::log (9.0));
    auto e = studioFrame (150.0);
    constexpr std::size_t fine = 30, gone = 64;
    e.harmonic[gone] = -140.0f;
    const auto full = studioFrame (150.0);
    const float base = (float) MenderNet::base (loudnessOf (e, 150.0), -20.0);
    double noise = 0.0, life = 0.0, wanted = 0.0;
    for (int t = 0; t < 900; ++t)
    {
        const auto wave = (float) (1.5 * std::sin (1.7 * t));
        change[fine] = wave;
        change[gone] = full.harmonic[gone] - (base + kFloor) + wave;
        Envelope half, all;
        r.mend (e, frameOf (e, 150.0), change.data(), doubt.data(), { true, 0.5, 1.0, 0.0 }, half);
        if (t > 300)
        {
            noise += std::pow (half.harmonic[fine] - e.harmonic[fine], 2.0);
            life += std::pow (half.harmonic[gone] - full.harmonic[gone], 2.0);
            wanted += wave * wave;
        }
    }
    CHECK (noise < 0.1 * wanted);
    CHECK (life > 0.6 * wanted);
}

TEST_CASE ("At the clean end the movement that the network could not know is given back", "[mending]")
{
    // The answer moves by 3 dB rms, the voice moved by 5: the error has 16 dB squared.
    Restorer r;
    Curve change {}, doubt;
    doubt.fill ((float) std::log (16.0));
    const auto e = studioFrame (150.0);
    Envelope out;
    double power = 0.0, middle = 0.0;
    int n = 0;
    for (int t = 0; t < 2600; ++t)
    {
        const double wave = std::sin (0.7 * t);
        change[30] = (float) (10.0 + 3.0 * std::numbers::sqrt2 * wave);
        r.mend (e, frameOf (e, 150.0), change.data(), doubt.data(), { true, 1.0, 1.0, 0.0 }, out);
        if (t > 600)
        {
            const double d = out.harmonic[30] - e.harmonic[30];
            middle += d;
            power += d * d;
            ++n;
        }
    }
    middle /= n;
    CHECK (std::abs (middle - 10.0) < 0.8);
    CHECK (std::abs (std::sqrt (power / n - middle * middle) - 5.0) < 0.35);
}

TEST_CASE ("What is made anew has a level of its own", "[mending]")
{
    auto e = studioFrame (150.0);
    for (std::size_t b = 0; b < K; ++b)
        if (bandAxis().centre[b] > 3400.0)
        {
            e.harmonic[b] = -120.0f;
            e.noise[b] = -160.0f;
        }
    const auto full = studioFrame (150.0);
    const float base = (float) MenderNet::base (loudnessOf (e, 150.0), -20.0);
    Curve change {}, doubt {};
    for (std::size_t b = 0; b < K; ++b)
    {
        change[b] = full.harmonic[b] - std::max (e.harmonic[b], base + kFloor);
        change[b + K] = full.noise[b] - std::max (e.noise[b], base + kNoiseFloor);
    }
    const auto at = [&] (double lost) {
        Restorer r;
        Envelope out;
        r.mend (e, frameOf (e, 150.0), change.data(), doubt.data(), { true, 0.5, lost, 0.0 }, out);
        return out;
    };
    constexpr std::size_t high = 64; // about 8 kHz
    REQUIRE (bandAxis().centre[high] > 5000.0);
    CHECK (std::abs (at (1.0).harmonic[high] - full.harmonic[high]) < 0.5f);
    CHECK (std::abs (at (0.5).noise[high] - (full.noise[high] - 6.02f)) < 1.0f);
    CHECK (at (0.0).harmonic[high] < base + kFloor + 1.0f);
    CHECK (std::abs (at (0.0).harmonic[20] - full.harmonic[20]) < 0.5f); // what is there is no business of this knob
    Restorer r;
    Envelope out;
    for (int t = 0; t < 100; ++t)
        r.mend (e, frameOf (e, 150.0), change.data(), doubt.data(), { true, 0.5, 1.0, 0.0 }, out);
    CHECK (r.edge() > 2800.0);
    CHECK (r.edge() < 3500.0);
}

TEST_CASE ("The enhancement takes away faults and leaves voices alone", "[mending]")
{
    const auto after = [] (float more, double from, double to, double amount) {
        Restorer r;
        Envelope out;
        std::array<float, K> moved {};
        for (int t = 0; t < 1400; ++t)
        {
            const double f0 = t % 5 == 4 ? 0.0 : 150.0;
            const auto e = studioFrame (f0, more, from, to);
            r.mend (e, frameOf (e, f0), nullptr, nullptr, { true, 0.5, 1.0, amount }, out);
            if (f0 > 0.0)
                for (std::size_t b = 0; b < K; ++b)
                    moved[b] = out.harmonic[b] - e.harmonic[b];
        }
        return moved;
    };
    const auto good = after (0.0f, 0.0, 0.0, 1.0), boom = after (16.0f, 2400.0, 4200.0, 1.0), half = after (16.0f, 2400.0, 4200.0, 0.5), slight = after (1.5f, 2400.0, 4200.0, 1.0);
    std::size_t in = 0, out = 0;
    while (bandAxis().centre[in] < 3100.0)
        ++in;
    while (bandAxis().centre[out] < 600.0)
        ++out;
    for (std::size_t b = 0; b < K; ++b)
        CHECK (std::abs (good[b] - good[out]) < 0.8f); // a voice without any movement is not quite an average one
    CHECK (std::abs (slight[in] - slight[out]) < 1.0f); // people differ by more than that
    CHECK (boom[in] - boom[out] < -6.0f);
    CHECK (boom[in] - boom[out] > -16.0f);
    CHECK (half[in] - half[out] < -2.5f);
    CHECK (half[in] - half[out] > boom[in] - boom[out] + 1.5f);

    // A session knows the recording from the first sample on: the enhancement starts where it had got to, and stands still.
    Restorer first, again;
    Envelope a, b;
    for (int t = 0; t < 1400; ++t)
        first.mend (studioFrame (150.0, 16.0f, 2400.0, 4200.0), frameOf (studioFrame (150.0, 16.0f, 2400.0, 4200.0), 150.0), nullptr, nullptr, { true, 0.5, 1.0, 1.0 }, a);
    const auto known = first.heard();
    CHECK (known.known());
    const auto e = studioFrame (150.0, 16.0f, 2400.0, 4200.0);
    auto f = frameOf (e, 150.0);
    f.colour = &known;
    again.mend (e, f, nullptr, nullptr, { true, 0.5, 1.0, 1.0 }, b);
    const float early = (b.harmonic[in] - e.harmonic[in]) - (b.harmonic[out] - e.harmonic[out]), late = (a.harmonic[in] - e.harmonic[in]) - (a.harmonic[out] - e.harmonic[out]);
    CHECK (std::abs (early - late) < 0.5f);
}

TEST_CASE ("A restoration that finds nothing gives the recording back, late but exact", "[mending][pipeline]")
{
    constexpr double fs = 48000.0;
    const auto x = singer (fs, 1.5, 140.0);
    for (const bool nets : { true, false })
    {
        Curve none {};
        std::vector<float> answer (2 * (std::size_t) kEnvelope, 0.0f);
        VoiceEngine e;
        ParamSet p;
        p.set (Param::Quality, 1);
        p.set (Param::RestoreOn, 1);
        e.setParameters (p);
        e.prepare (fs, 256, setups (nets ? testMender (answer, { 1, 1, 1 }) : nullptr));
        CHECK (e.latency() == e.latencyOf (Quality::Balanced, true));
        CHECK ((e.latencyOf (Quality::Balanced, true) > e.latencyOf (Quality::Balanced)) == nets);
        auto l = x, r = x;
        for (int at = 0; at + 256 <= (int) x.size(); at += 256)
        {
            float* io[2] { l.data() + at, r.data() + at };
            e.process (io, 2, 256);
        }
        double worst = 0.0;
        for (std::size_t i = (std::size_t) e.latency(); i < x.size() / 256 * 256; ++i)
            worst = std::max (worst, (double) std::abs (l[i] - x[i - (std::size_t) e.latency()]));
        CHECK (worst < 1.0e-3);
        CHECK (e.telemetry().restoring);
        CHECK (none[0] == 0.0f);
    }
}

TEST_CASE ("The restoration is switched on and off without a click or an allocation, and moves the sound by what the network says", "[mending][engine][rt]")
{
    constexpr double fs = 48000.0;
    std::vector<float> answer (2 * (std::size_t) kEnvelope, 0.0f);
    for (std::size_t b = 0; b < K; ++b)
        if (bandAxis().centre[b] > 1500.0)
            answer[b] = answer[b + K] = 9.0f; // the network finds the recording dull
    VoiceEngine e;
    ParamSet p;
    p.set (Param::Quality, 0);
    e.setParameters (p);
    e.prepare (fs, 128, setups (testMender (answer, { 1, 1 })));
    const auto x = singer (fs, 6.0, 140.0);
    auto l = x, r = x;
    std::size_t allocations = 0;
    for (int at = 0, k = 0; at + 128 <= (int) x.size(); at += 128, ++k)
    {
        if (k == 500)
            p.set (Param::RestoreOn, 1);
        if (k == 1900)
            p.set (Param::RestoreOn, 0);
        e.setParameters (p);
        float* io[2] { l.data() + at, r.data() + at };
        {
            const ScopedAllocationCounter count;
            e.process (io, 2, 128);
            allocations += count.allocations();
        }
        e.collect();
    }
    CHECK (allocations == 0);
    // Share of the power above 2 kHz (one pole), before, while and after.
    const auto bright = [] (const std::vector<float>& y, std::size_t from, std::size_t to) {
        double low = 0.0, high2 = 0.0, all2 = 0.0;
        for (std::size_t i = from; i < to; ++i)
        {
            low += 0.23 * (y[i] - low);
            high2 += std::pow (y[i] - low, 2.0);
            all2 += y[i] * y[i];
        }
        return 10.0 * std::log10 (high2 / all2);
    };
    const auto second = [&] (double s) { return (std::size_t) (s * fs); };
    CHECK (std::abs (bright (l, second (0.5), second (1.3)) - bright (x, second (0.45), second (1.25))) < 0.7);
    CHECK (bright (l, second (3.0), second (5.0)) > bright (x, second (3.0), second (5.0)) + 2.0);
    CHECK (e.latency() == e.latencyOf (Quality::Live));
    float step = 0.0f, own = 0.0f;
    for (std::size_t i = 1; i < x.size(); ++i)
    {
        step = std::max (step, std::abs (l[i] - l[i - 1]));
        own = std::max (own, std::abs (x[i] - x[i - 1]));
    }
    CHECK (step < 3.2f * own); // 9 dB more highs are 2.8 times as steep
}

TEST_CASE ("The recording and the person's own voice are two witnesses, each heard as far as it is sure", "[mending][engine]")
{
    constexpr double fs = 48000.0;
    const auto x = singer (fs, 3.0, 140.0);
    const auto distance = [&x] (float doubt, bool same) {
        std::vector<float> answer (2 * (std::size_t) kEnvelope, 0.0f);
        std::fill (answer.begin() + kEnvelope, answer.end(), doubt);
        const auto nets = setups (testMender (answer, { 1, 1 }));
        std::vector<ReferenceTake> takes (1);
        const auto r = singer (fs, 4.0, 210.0, 7, 1.2);
        analyseRecording (r.data(), (int) r.size(), fs, {}, takes[0].track);
        VoiceNormal n;
        REQUIRE (normalOf ({ &takes[0].track }, n));
        takes[0].content = listen (nets[1].listener, takes[0].track, n.top);
        std::string error;
        auto set = std::make_shared<VoiceSet>();
        set->model[1] = buildVoice (nets[1].core, takes, 1.0, error);
        REQUIRE (set->model[1] != nullptr);
        VoiceEngine e;
        ParamSet p;
        p.set (Param::Quality, 1);
        p.set (Param::RestoreOn, 1);
        p.set (Param::SamePerson, same ? 1 : 0);
        p.set (Param::Texture, 100);
        p.set (Param::Emotion, 100);
        e.setParameters (p);
        e.prepare (fs, 256, nets);
        e.setVoice (VoiceEngine::TargetA, set);
        auto y = x;
        for (int at = 0; at + 256 <= (int) x.size(); at += 256)
        {
            float* io[1] { y.data() + at };
            e.process (io, 1, 256);
        }
        double off = 0.0, all = 0.0;
        for (std::size_t i = (std::size_t) e.latency() + 20000; i < x.size() / 256 * 256; ++i)
        {
            const double was = x[i - (std::size_t) e.latency()];
            off += std::pow (y[i] - was, 2.0);
            all += was * was;
        }
        return 10.0 * std::log10 (off / all);
    };
    const double sure = distance (-2.0f, true), unsure = distance (7.0f, true), changed = distance (-2.0f, false);
    INFO (sure << " " << unsure << " " << changed);
    CHECK (sure < -18.0);        // the recording is certain: it stays, at its own pitch
    CHECK (unsure > sure + 8.0); // it is not: the voice speaks
    CHECK (changed > sure + 8.0); // somebody else: a conversion like any other
}

TEST_CASE ("Random menders and rubbish do no harm, and files of another kind are refused", "[mending][engine]")
{
    constexpr double fs = 44100.0;
    std::string error;
    const auto l = listenerFile(), m = menderFile();
    CHECK (MenderNet::read (l.data(), l.size(), error) == nullptr);
    CHECK (ListenerNet::read (m.data(), m.size(), error) == nullptr);
    CHECK (MenderNet::read (m.data(), m.size() - 9, error) == nullptr);
    VoiceEngine e;
    ParamSet p;
    p.set (Param::Quality, 2);
    p.set (Param::RestoreOn, 1);
    p.set (Param::Restore, 100);
    p.set (Param::Enhance, 100);
    p.set (Param::SamePerson, 1);
    e.setParameters (p);
    e.prepare (fs, 512, setups (testMender()));
    auto x = singer (fs, 2.0, 130.0);
    for (int i = 20000; i < 20400; ++i)
        x[(std::size_t) i] = i % 3 == 0 ? std::nanf ("") : 1.0e30f;
    for (int i = 40000; i < 52000; ++i)
        x[(std::size_t) i] = 0.0f;
    float peak = 0.0f;
    for (int at = 0; at + 512 <= (int) x.size(); at += 512)
    {
        float* io[1] { x.data() + at };
        e.process (io, 1, 512);
        for (int i = 0; i < 512; ++i)
            peak = std::isfinite (io[0][i]) ? std::max (peak, std::abs (io[0][i])) : 1.0e9f;
    }
    CHECK (peak < 200.0f);
}
