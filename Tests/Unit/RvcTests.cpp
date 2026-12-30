#include "Large/Rvc/Cleanup.h"
#include "Large/Rvc/RvcLive.h"
#include "Large/Rvc/RvcTools.h"
#include "Large/Rvc/Vad.h"
#include "Large/Signal.h"
#include "Support/Echo.h"
#include "Support/Signals.h"

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <algorithm>
#include <cmath>
#include <numbers>
#include <random>

using namespace zygote::large;
namespace test = zygote::test;

namespace
{
double decibels (const std::vector<float>& x, std::size_t from, std::size_t to)
{
    double e = 0.0;
    for (std::size_t i = from; i < to; ++i)
        e += (double) x[i] * x[i];
    return 10.0 * std::log10 (e / (double) (to - from) + 1.0e-20);
}
std::vector<float> noise (std::size_t n, float loud, unsigned seed = 1)
{
    std::mt19937 dice (seed);
    std::normal_distribution<float> normal (0.0f, loud);
    std::vector<float> x (n);
    for (auto& v : x)
        v = normal (dice);
    return x;
}
} // namespace

TEST_CASE ("What RVC and Applio do with a pitch", "[rvc]")
{
    CHECK (std::abs (nearestNote (441.0) - 440.0) < 0.01);
    CHECK (std::abs (nearestNote (452.0) - 440.0) < 0.01); // by hertz
    CHECK (std::abs (nearestNote (454.0) - 466.16) < 0.01);
    CHECK (nearestNote (5000.0) < 1050.0); // it knows notes up to C6
    std::vector<double> hz { 0.0, 450.0, 0.0, 261.0 };
    autotune (hz, 0.5);
    CHECK (hz[0] == 0.0); // where nobody sings nothing begins to hum
    CHECK (std::abs (hz[1] - 445.0) < 0.01);
    CHECK (std::abs (hz[3] - 0.5 * (261.0 + 261.63)) < 0.01);
    CHECK (proposedKey ({ 0.0, 100.0, 100.0, 100.0 }, 200.0) == 12);
    CHECK (proposedKey ({ 200.0, 0.0, 200.0 }, 155.0) == -4);
    CHECK (proposedKey ({ 80.0, 80.0 }, 1000.0) == 12); // an octave at the most
    CHECK (proposedKey ({ 0.0, 0.0 }, 155.0) == 0);
    CHECK (stepOf (0.0) == 1.0f);
    CHECK (stepOf (1100.0) == 255.0f);
    CHECK (stepOf (3000.0) == 255.0f);
    for (double f = 60.0; f < 1000.0; f *= 1.1)
        CHECK (stepOf (f) <= stepOf (1.1 * f));
}

TEST_CASE ("Volume Envelope lays the loudness of the original on what was made", "[rvc]")
{
    // Loud, then quiet; what was made is the other way round.
    constexpr std::size_t n = 48000;
    auto original = noise (4 * n, 0.1f), made = noise (4 * n, 0.02f, 2);
    for (std::size_t i = 2 * n; i < 4 * n; ++i)
    {
        original[i] *= 0.1f;
        made[i] *= 5.0f;
    }
    auto y = made;
    withLoudnessOf (original, 48000.0, y, 48000.0, 1.0);
    CHECK (y == made);
    withLoudnessOf (original, 48000.0, y, 48000.0, 0.0);
    CHECK (std::abs (decibels (y, n / 2, 3 * n / 2) - decibels (original, n / 2, 3 * n / 2)) < 0.3);
    CHECK (std::abs (decibels (y, 5 * n / 2, 7 * n / 2) - decibels (original, 5 * n / 2, 7 * n / 2)) < 0.3);
    y = made;
    withLoudnessOf (original, 48000.0, y, 48000.0, 0.5);
    CHECK (std::abs (decibels (y, n / 2, 3 * n / 2) - 0.5 * (decibels (original, n / 2, 3 * n / 2) + decibels (made, n / 2, 3 * n / 2))) < 0.3);
    // The same while it sounds.
    for (const double keep : { 1.0, 0.0 })
    {
        LoudnessFollower f;
        y = made;
        for (std::size_t at = 0; at < y.size(); at += 480)
        {
            double power = 0.0;
            for (std::size_t i = at; i < at + 480; ++i)
                power += (double) original[i] * original[i];
            f.process (power / 480.0, y.data() + at, 480, keep);
        }
        if (keep == 1.0)
            CHECK (y == made);
        else
        {
            CHECK (std::abs (decibels (y, n, 2 * n) - decibels (original, n, 2 * n)) < 0.3);
            CHECK (std::abs (decibels (y, 3 * n, 4 * n) - decibels (original, 3 * n, 4 * n)) < 0.3);
        }
    }
}

TEST_CASE ("Rumble goes and the voice stays, and resonances move the right way", "[rvc]")
{
    const auto tone = [] (double hz, double offset) {
        std::vector<float> x (32000);
        for (std::size_t i = 0; i < x.size(); ++i)
            x[i] = (float) (offset + 0.3 * std::sin (2.0 * std::numbers::pi * hz * (double) i / 16000.0));
        return x;
    };
    for (const double hz : { 15.0, 200.0 })
    {
        auto x = tone (hz, 0.2), once = x;
        const auto before = decibels (tone (hz, 0.0), 8000, 24000);
        withoutRumble (x);
        RumbleFilter f;
        for (auto& v : once)
            v = f.next (v);
        if (hz < 48.0)
            CHECK ((decibels (x, 8000, 24000) < before - 40.0 && decibels (once, 16000, 32000) < before - 40.0));
        else
            CHECK ((std::abs (decibels (x, 8000, 24000) - before) < 0.05 && std::abs (decibels (once, 16000, 32000) - before) < 0.05));
    }
    // Pulses through one resonance at 1000 Hz.
    std::vector<float> voice (32000, 0.0f);
    double a = 0.0, b = 0.0;
    const double r = 0.97, w = 2.0 * std::numbers::pi * 1000.0 / 16000.0;
    for (std::size_t i = 0; i < voice.size(); ++i)
    {
        const double y = (i % 107 == 0 ? 0.2 : 0.0) + 2.0 * r * std::cos (w) * a - r * r * b;
        b = std::exchange (a, y);
        voice[i] = (float) y;
    }
    const auto middle = [] (const std::vector<float>& x) { // of its spectrum
        double sum = 0.0, all = 0.0;
        for (double hz = 200.0; hz < 4000.0; hz += 20.0)
        {
            double re = 0.0, im = 0.0;
            for (std::size_t i = 8000; i < 16000; ++i)
            {
                re += x[i] * std::cos (2.0 * std::numbers::pi * hz * (double) i / 16000.0);
                im += x[i] * std::sin (2.0 * std::numbers::pi * hz * (double) i / 16000.0);
            }
            sum += hz * (re * re + im * im);
            all += re * re + im * im;
        }
        return sum / all;
    };
    auto same = voice, wide = voice, narrow = voice;
    FormantShift shift;
    CHECK (FormantShift::isNeutral (1.0, 1.0));
    CHECK_FALSE (FormantShift::isNeutral (1.0, 1.2));
    shift.whole (wide, 1.0, 1.3);
    shift.whole (narrow, 1.0, 0.75);
    REQUIRE (wide.size() == same.size());
    const double usual = middle (same), below = middle (narrow), above = middle (wide);
    INFO (usual << " Hz; timbre 0.75: " << below << ", 1.3: " << above);
    CHECK (above > usual + 50.0); // a smaller body
    CHECK (below < usual - 50.0);
}

TEST_CASE ("The quick resampler says what the other one says", "[rvc]")
{
    std::vector<float> x (44100);
    for (std::size_t i = 0; i < x.size(); ++i)
        x[i] = (float) (0.4 * std::sin (0.031 * (double) i) + 0.2 * std::sin (0.6 * (double) i + 1.0));
    for (const auto& [from, to] : { std::pair { 44100.0, 16000.0 }, std::pair { 48000.0, 44100.0 }, std::pair { 16000.0, 32000.0 }, std::pair { 40000.0, 96000.0 }, std::pair { 44100.0, 44100.0 }, std::pair { 47999.3, 44100.0 } })
    {
        const auto a = resample (x, from, to), b = resampleQuickly (x, from, to);
        REQUIRE (a.size() == b.size());
        double worst = 0.0;
        for (std::size_t i = 0; i < a.size(); ++i)
            worst = std::max (worst, (double) std::abs (a[i] - b[i]));
        INFO (from << " to " << to);
        CHECK (worst < 2.0e-6);
    }
}

TEST_CASE ("The gate knows a voice from a quiet room, whatever the size of the pieces", "[rvc]")
{
    const int piece = GENERATE (160, 480, 700, 4000);
    auto x = test::voice (48000, 16000.0, 180.0);
    const auto room = noise (16000, 0.0005f);
    x.insert (x.begin(), room.begin(), room.end()); // a second of the room, three of a voice
    Vad vad;
    int early = 0, late = 0, count = 0;
    for (std::size_t at = 0; at + (std::size_t) piece <= x.size(); at += (std::size_t) piece)
    {
        const bool speaks = vad.isSpeech (x.data() + at, piece);
        if (at + (std::size_t) piece < 15000)
            early += speaks ? 1 : 0;
        else if (at > 24000)
        {
            late += speaks ? 1 : 0;
            ++count;
        }
    }
    CHECK (early == 0);
    CHECK (late > 9 * count / 10);
}

TEST_CASE ("Audio Cleanup: Light takes steady noise away and leaves what is louder", "[rvc]")
{
    constexpr std::size_t n = 48000;
    auto x = noise (4 * n, 0.003f);
    std::vector<float> clean (4 * n, 0.0f);
    for (std::size_t i = 2 * n; i < 3 * n; ++i)
        clean[i] = (float) (0.2 * std::sin (2.0 * std::numbers::pi * 440.0 * (double) i / 48000.0));
    for (std::size_t i = 0; i < x.size(); ++i)
        x[i] += clean[i];
    auto y = x;
    cleanLightly (y, 12.0);
    REQUIRE (y.size() == x.size());
    const double gone = decibels (x, n, 2 * n - 4800) - decibels (y, n, 2 * n - 4800);
    INFO ("noise lower by " << gone << " dB");
    CHECK (gone > 4.0);
    CHECK (gone < 13.0);
    CHECK (std::abs (decibels (y, 2 * n + 4800, 3 * n - 4800) - decibels (clean, 2 * n + 4800, 3 * n - 4800)) < 0.5);
}

TEST_CASE ("A voice of RVC a moment at a time", "[rvc][large]")
{
    const auto folder = std::filesystem::temp_directory_path() / "zygote_rvc_moments";
    const auto home = test::installRvcEcho (folder);
    RvcVoice voice;
    std::ifstream in (home / "kind.txt");
    const auto kind = RvcKind::read ({ std::istreambuf_iterator<char> (in), {} });
    REQUIRE (kind);
    CHECK (RvcKind::read (kind->text()) == kind);
    CHECK_FALSE (RvcKind::read ("something else"));
    CHECK (kind->rate() == 48000);
    CHECK (kind->speakers == 2);
    voice.kind = *kind;
    voice.folder = home;
    voice.ear = folder;
    const LargeNets::Setup setup { ZYGOTE_ORT_LIBRARY, folder, -1, 1 };
    auto talk = std::make_shared<RvcMoments::Talk>();
    talk->onlyVoice = false;
    std::string error;
    const int chunk = GENERATE (2, 5, 25);
    auto m = RvcMoments::open (setup, voice, PitchEar::Fcpe, { chunk, 5, 100 }, talk, {}, error);
    INFO (error);
    REQUIRE (m != nullptr);
    CHECK (m->rate() == 48000.0);
    CHECK (m->heardRate() == 16000.0);
    CHECK (m->step() == 480 * chunk);
    const auto run = [&] (const std::vector<float>& x) {
        m->reset();
        const auto taking = (std::size_t) m->heardSamples (m->step()), all = taking + (std::size_t) m->heardSamples (m->reach());
        std::vector<float> y, some ((std::size_t) m->step());
        for (std::size_t at = 0; at + all <= x.size(); at += taking)
        {
            REQUIRE (m->next (x.data() + at, some.data(), error));
            y.insert (y.end(), some.begin(), some.end());
        }
        return y;
    };
    const auto x = test::bursts (16000.0, 6.0, false);
    const auto y = run (x);
    // Both loudnesses side by side, at the rate of the ear.
    std::vector<float> slow (y.size() / 3);
    for (std::size_t i = 0; i < slow.size(); ++i)
        slow[i] = (y[3 * i] + y[3 * i + 1] + y[3 * i + 2]) / 3.0f;
    CHECK (std::abs (test::laterBy (x, slow, 16000.0, 1.0)) < 0.0151);
    CHECK (run (x) == y); // the same again after a reset
    // It hums at the pitch that it is told to, and the hum goes on from chunk to chunk without a step.
    const std::vector<float> steady = noise (48000, 0.1f);
    for (const float up : { 0.0f, 12.0f })
    {
        talk->semitones = up;
        const auto z = run (steady);
        const double wanted = 180.0 * std::exp2 (up / 12.0);
        double best = 0.0, at = 0.0;
        for (double hz = wanted - 5.0; hz < wanted + 5.0; hz += 0.1)
        {
            double re = 0.0, im = 0.0;
            for (std::size_t i = 48000; i < 96000; ++i)
            {
                re += z[i] * std::cos (2.0 * std::numbers::pi * hz * (double) i / 48000.0);
                im += z[i] * std::sin (2.0 * std::numbers::pi * hz * (double) i / 48000.0);
            }
            if (const double e = re * re + im * im; e > best)
            {
                best = e;
                at = hz;
            }
        }
        CHECK (std::abs (at - wanted) < 3.0);
        const double line = std::sqrt (2.0 * best) / 48000.0, all = std::pow (10.0, 0.05 * decibels (z, 48000, 96000));
        INFO (at << " Hz has " << line << " of " << all);
        CHECK (line > 0.9 * all); // nearly all of it lies in one line: the phase never jumps
    }
    talk->semitones = 0.0f;
    // The gate: what is below the threshold is silence, and the networks rest.
    talk->silence = -40.0f;
    const auto quiet = run (noise (32000, 0.001f));
    CHECK (std::all_of (quiet.begin(), quiet.end(), [] (float v) { return v == 0.0f; }));
    talk->silence = -60.0f;
    double seconds = -1.0;
    CHECK (m->rehearse (seconds, error));
    CHECK (seconds >= 0.0);
    // What is missing is said.
    CHECK (RvcMoments::open (setup, voice, PitchEar::Crepe, { chunk, 5, 100 }, talk, {}, error) == nullptr);
    CHECK (error.find ("crepe") != std::string::npos);
    voice.ear = folder / "nobody";
    CHECK (RvcMoments::open (setup, voice, PitchEar::Fcpe, { chunk, 5, 100 }, talk, {}, error) == nullptr);
    CHECK (error.find ("not installed") != std::string::npos);
    std::error_code ec;
    m.reset();
    std::filesystem::remove_all (folder, ec);
}
