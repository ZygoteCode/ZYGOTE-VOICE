// The natural engine's plain arithmetic against numbers of the laboratory (ML/zvista/seedvc.py, whisper.py, Kaldi's filter bank).
#include "Large/Natural.h"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <numeric>

using namespace zygote::large;
using Catch::Approx;

namespace
{
constexpr double kTurn = 6.283185307179586;

/** A gliding tone with 29 partials that grows and fades, 3 s at 16 kHz. */
std::vector<float> glide()
{
    std::vector<float> x (48000);
    double phase = 0.0;
    for (std::size_t i = 0; i < x.size(); ++i)
    {
        const double t = (double) i / 16000.0;
        phase += 150.0 * std::exp2 (0.3 * std::sin (kTurn * 0.7 * t)) / 16000.0;
        double s = 0.0;
        for (int k = 1; k < 30; ++k)
            s += std::sin (kTurn * k * phase) / k;
        x[i] = (float) (0.2 * s * (0.6 + 0.4 * std::sin (kTurn * 1.9 * t)));
    }
    return x;
}

template <typename F>
std::vector<float> melody (F&& hz, int seconds = 6)
{
    std::vector<float> out ((std::size_t) seconds * 100);
    for (std::size_t i = 0; i < out.size(); ++i)
        out[i] = (float) hz ((double) i / 100.0);
    return out;
}
double sung (double s)
{
    static constexpr double steps[] { 0, 2, 4, 5, 7, 5 };
    return 220.0 * std::exp2 (steps[(int) s % 6] / 12.0 + 0.04 * std::sin (kTurn * 5.5 * s));
}
double told (double s) { return 120.0 * std::exp2 (0.35 * std::sin (kTurn * 0.9 * s) + 0.1 * std::sin (kTurn * 2.3 * s)); }
} // namespace

TEST_CASE ("What Whisper and CAMPPlus read is what the laboratory gives them", "[large][natural]")
{
    const auto x = glide();
    const auto w = melForWords (x, 0);
    REQUIRE ((w.frames == 3000 && w.bands == 80));
    const auto at = [] (const MelRows& m, int row, int band) { return m.rows[(std::size_t) (row * m.bands + band)]; };
    CHECK (at (w, 0, 5) == Approx (0.81944).margin (2.0e-3));
    CHECK (at (w, 7, 0) == Approx (-0.5355).margin (2.0e-3));
    CHECK (at (w, 100, 12) == Approx (0.71275).margin (2.0e-3));
    CHECK (at (w, 211, 40) == Approx (0.56895).margin (2.0e-3));
    CHECK (at (w, 150, 79) == Approx (-0.76753).margin (2.0e-3));
    CHECK (at (w, 2999, 3) == Approx (-0.76753).margin (2.0e-3));
    const auto fine = melForWords (x, 0, 128); // what the large Whisper reads
    REQUIRE ((fine.frames == 3000 && fine.bands == 128));
    CHECK (at (fine, 0, 5) == Approx (0.96664).margin (2.0e-3));
    CHECK (at (fine, 7, 0) == Approx (-0.61126).margin (2.0e-3));
    CHECK (at (fine, 100, 20) == Approx (0.70403).margin (2.0e-3));
    CHECK (at (fine, 100, 60) == Approx (0.31746).margin (2.0e-3));
    CHECK (at (fine, 250, 127) == Approx (-0.70854).margin (2.0e-3));
    CHECK (at (fine, 299, 3) == Approx (0.17751).margin (2.0e-3));
    const auto later = melForWords (x, 16000); // the same sound seen from its second second on
    CHECK (at (later, 111, 40) == Approx (at (w, 211, 40)).margin (1.0e-3));
    const auto b = bankForWho (x);
    REQUIRE ((b.frames == 298 && b.bands == 80));
    CHECK (at (b, 0, 5) == Approx (-0.5306).margin (5.0e-3));
    CHECK (at (b, 7, 0) == Approx (-7.7158).margin (2.0e-2));
    CHECK (at (b, 100, 12) == Approx (-1.7344).margin (5.0e-3));
    CHECK (at (b, 211, 40) == Approx (-0.0012).margin (5.0e-3));
    CHECK (at (b, 297, 3) == Approx (-4.2154).margin (2.0e-2));
    CHECK (bankForWho (std::vector<float> (399)).frames == 0);
}

TEST_CASE ("Who sings and who speaks, and by how many octaves a song moves", "[large][natural]")
{
    const auto song = melody (sung), speech = melody (told);
    CHECK (held (song) == Approx (1.0));
    CHECK (held (speech) == Approx (0.3167).margin (0.002));
    CHECK (held ({}) == 0.0);
    CHECK (held (std::vector<float> (600, 0.0f)) == 0.0);
    CHECK (octavesFor (song, speech) == 0); // a voice that only speaks reaches higher than it speaks
    CHECK (octavesFor (song, melody ([] (double s) { return 2.0 * sung (s); })) == 1);
    CHECK (octavesFor (melody ([] (double s) { return 4.0 * sung (s); }), speech) == -2);
    CHECK (octavesFor (speech, song) == 1);
    CHECK (octavesFor (std::vector<float> (600, 0.0f), song) == 0);
}

TEST_CASE ("A breath is not sung, and the creak at the end of a sentence is", "[large][natural]")
{
    std::vector<float> hz, sure;
    const auto add = [&] (int n, float f, float s) {
        hz.insert (hz.end(), (std::size_t) n, f);
        sure.insert (sure.end(), (std::size_t) n, s);
    };
    add (60, 105.0f, 0.12f); // a breath: a hum that nobody makes
    add (10, 0.0f, 0.01f);
    add (50, 200.0f, 0.90f); // a voice
    add (20, 190.0f, 0.08f); // that dies away
    add (20, 185.0f, 0.05f); // and is lost
    add (15, 95.0f, 0.30f);  // an octave below, never certain
    const auto s = sungOf (hz, sure);
    REQUIRE (s.size() == hz.size());
    const auto count = [&s] (std::size_t a, std::size_t b) { return std::count_if (s.begin() + (std::ptrdiff_t) a, s.begin() + (std::ptrdiff_t) b, [] (float f) { return f > 0.0f; }); };
    CHECK (count (0, 70) == 0);
    CHECK (count (70, 140) == 70);
    CHECK (count (140, 175) == 0);
    CHECK (s[100] == 200.0f);
    CHECK (sungOf ({}, {}).empty());
}

TEST_CASE ("Consonants are found where the highs come up", "[large][natural]")
{
    std::vector<float> x (88200, 0.0f);
    for (std::size_t i = 0; i < x.size(); ++i)
    {
        const double t = (double) i / 44100.0;
        const bool hiss = t > 0.9 && t < 1.05;
        double v = 0.0;
        if (hiss)
            for (double f = 4300.0; f < 9800.0; f += 137.0)
                v += 0.01 * std::sin (kTurn * f * t + f);
        else
            for (int k = 1; k < 12; ++k)
                v += 0.1 * std::sin (kTurn * 200.0 * k * t) / k;
        x[i] = (float) v;
    }
    const auto c = consonantsOf (x, 172);
    REQUIRE (c.size() == 172);
    CHECK (c[(std::size_t) (0.97 * 44100 / 512)] > 0.9f);
    CHECK (c[(std::size_t) (0.4 * 44100 / 512)] < 0.05f);
    CHECK (c[(std::size_t) (1.6 * 44100 / 512)] < 0.05f);
}

TEST_CASE ("Where the performer is silent nothing is heard", "[large][natural]")
{
    std::vector<float> a (88200, 0.0f);
    for (std::size_t i = 0; i < a.size(); ++i)
        if (i < 30000 || i > 60000)
            a[i] = 0.3f * (float) std::sin (kTurn * 220.0 * (double) i / 44100.0);
    auto y = a;
    for (std::size_t i = 45000; i < 45400; ++i)
        y[i] = 0.05f * (float) std::sin (kTurn * 900.0 * (double) i / 44100.0); // a small sound that nobody has made
    const auto was = y;
    hush (a, y);
    float left = 0.0f, tones = 0.0f;
    for (std::size_t i = 0; i < y.size(); ++i)
        if (i > 44000 && i < 46500)
            left = std::max (left, std::abs (y[i]));
        else if (i < 29000 || i > 61500)
            tones = std::max (tones, std::abs (y[i] - was[i]));
    CHECK (left < 0.004f);
    CHECK (tones < 1.0e-6f);
}

TEST_CASE ("The example is made of the seconds that the performance needs", "[large][natural]")
{
    // A voice of 60 s with twelve sounds, five seconds of each; the performance needs only the eighth and the eleventh.
    const auto fill = [] (int seconds, auto&& kind) {
        Heard h;
        h.slow.resize ((std::size_t) seconds * 16000);
        h.words.assign ((std::size_t) seconds * 50 * Heard::kWords, 0.0f);
        h.hz.assign ((std::size_t) seconds * 100, 150.0f);
        for (std::size_t i = 0; i < h.slow.size(); ++i)
            h.slow[i] = 0.3f * (float) std::sin (0.06 * (double) i) * (i % 32000 < 1600 ? 0.01f : 1.0f); // a pause every two seconds
        for (int i = 0; i < seconds * 50; ++i)
            h.words[(std::size_t) i * Heard::kWords + (std::size_t) kind (i)] = 5.0f;
        return h;
    };
    const auto voice = fill (60, [] (int i) { return i / 250; }), performance = fill (6, [] (int i) { return i < 150 ? 7 : 10; });
    const auto parts = exampleFor (performance, voice, 0.0, 20.0);
    REQUIRE_FALSE (parts.empty());
    int sum = 0;
    std::array<int, 12> of {};
    for (std::size_t i = 0; i < parts.size(); ++i)
    {
        CHECK (parts[i].first < parts[i].second);
        if (i > 0)
            CHECK (parts[i].first >= parts[i - 1].second);
        for (int k = parts[i].first; k < parts[i].second; ++k, ++sum)
            ++of[(std::size_t) (k / 250)];
    }
    CHECK (sum <= 1000);
    CHECK (sum > 800);
    CHECK (of[7] > 50);
    CHECK (of[10] > 50);
    // Only the second half of it: the eleventh sound alone counts.
    std::array<int, 12> half {};
    for (const auto& [from, to] : exampleFor (performance, voice, 0.0, 3.0, false, 150, 300))
        for (int k = from; k < to; ++k)
            ++half[(std::size_t) (k / 250)];
    CHECK (half[10] > 50);
    CHECK (half[7] == 0);
    // A recording that is mended by itself is not shown the passage in question, though nothing is nearer to it.
    for (const auto& [from, to] : exampleFor (voice, voice, 0.0, 20.0, true, 1750, 2000))
        CHECK ((to <= 1750 || from >= 2000));
    // Whoever has not more than that is shown as a whole, but for a last word that breaks off.
    auto brief = fill (12, [] (int i) { return i / 250; });
    const auto cut = exampleFor (performance, brief, 0.0, 20.0);
    REQUIRE (cut.size() == 1);
    CHECK ((cut[0].first == 0 && cut[0].second > 549 && cut[0].second <= 600));
    std::fill (brief.slow.end() - 8000, brief.slow.end(), 0.0f);
    CHECK (exampleFor (performance, brief, 0.0, 20.0) == std::vector<std::pair<int, int>> { { 0, 600 } });
}

TEST_CASE ("Long performances are cut into phrases where it is calm, and none is a short rest", "[large][natural]")
{
    constexpr int kRoom = 856;
    const double each = 512.0 / 44100.0;
    for (const int rows : { 40, 856, 857, 900, 1200, 1700, 2600, 9000 })
    {
        INFO (rows);
        std::vector<float> calm ((std::size_t) (rows * each * 50.0) + 2, -20.0f);
        for (std::size_t i = 0; i < calm.size(); i += 130) // a pause every 2.6 seconds
            calm[i] = -70.0f;
        const auto p = phrasesOf (calm, rows, kRoom);
        REQUIRE_FALSE (p.empty());
        CHECK ((p.front().first == 0 && p.back().second == rows));
        for (std::size_t i = 0; i < p.size(); ++i)
        {
            CHECK (p[i].second - p[i].first <= kRoom);
            if (rows > kRoom)
                CHECK (p[i].second - p[i].first >= 280);
            if (i > 0)
            {
                CHECK (p[i - 1].second - p[i].first == 16);
                CHECK (calm[(std::size_t) (p[i].first * each * 50.0)] == -70.0f); // cut in a pause
            }
        }
    }
}

TEST_CASE ("Quiet and loud recordings reach the networks alike, without rumble, and nothing moves in time", "[large][natural]")
{
    const int n = 3 * 44100;
    std::vector<float> clean ((std::size_t) n), rough ((std::size_t) n);
    for (int i = 0; i < n; ++i)
    {
        const double t = i / 44100.0;
        clean[(std::size_t) i] = (float) (0.004 * std::sin (6.283185307 * 180.0 * t) * (0.6 + 0.4 * std::sin (6.283185307 * 1.5 * t)));
        rough[(std::size_t) i] = 60.0f * (clean[(std::size_t) i] + 0.002f + (float) (0.003 * std::sin (6.283185307 * 9.0 * t)));
    }
    auto a = clean, b = rough;
    const double quiet = evenOut (a), loud = evenOut (b);
    CHECK (std::abs (loud - quiet - 20.0 * std::log10 (60.0)) < 0.2);
    double apart = 0.0, whole = 0.0, off = 0.0;
    const double gain = std::pow (10.0, (-20.0 - quiet) / 20.0);
    for (std::size_t i = 8820; i < (std::size_t) n - 8820; ++i)
    {
        apart += (a[i] - b[i]) * (a[i] - b[i]);
        off += (a[i] - gain * clean[i]) * (a[i] - gain * clean[i]);
        whole += a[i] * a[i];
    }
    CHECK (std::sqrt (apart / whole) < 0.02);
    CHECK (std::sqrt (off / whole) < 0.01);
    auto again = a;
    CHECK (std::abs (evenOut (again) + 20.0) < 0.05);
    std::vector<float> nothing (44100, 0.0f);
    CHECK (evenOut (nothing) < -75.0);
    CHECK (std::all_of (nothing.begin(), nothing.end(), [] (float v) { return std::abs (v) < 1.0e-9f; }));
}

TEST_CASE ("The height of a mood is what somebody speaks above his usual pitch: a small rise is believed by half, a large one nearly whole", "[large][natural]")
{
    // The print of nobody in particular: the formula then says one usual pitch, whatever is spoken.
    std::array<float, 192> nobody {};
    const auto at = [&] (double hz) { return 12.0 * aboveUsual (nobody, std::vector<float> (300, (float) hz)); };
    double low = 40.0, high = 1500.0; // his usual pitch: the highest that has no mood in it
    for (int i = 0; i < 60; ++i)
        (at (std::sqrt (low * high)) > 0.0 ? high : low) = std::sqrt (low * high);
    CHECK ((low > 80.0 && low < 400.0));
    CHECK (at (low * 0.5) == 0.0); // nothing downwards
    CHECK (std::abs (at (low * std::exp2 (1.0 / 12.0)) - 0.5) < 0.01);
    CHECK (std::abs (at (low * std::exp2 (5.0 / 12.0)) - 25.0 / 6.0) < 0.01);
    auto pauses = std::vector<float> (300, 0.0f); // where there is no pitch nothing is said about it
    CHECK (aboveUsual (nobody, pauses) == 0.0);
    std::fill (pauses.begin(), pauses.begin() + 100, (float) (low * 2.0));
    CHECK (std::abs (12.0 * aboveUsual (nobody, pauses) - 144.0 / 13.0) < 0.01);
}

TEST_CASE ("A ruined recording is believed where it is still good", "[large][natural]")
{
    // The mended voice lacks a detail of 3 dB that the recording has; the recording was made by a microphone that is 20 dB duller above band 64, and has noise 20 dB too loud in the bands from 100 on.
    // Whoever judges it says 1 dB below that band and 20 above it.
    constexpr int rows = 200, bands = 128;
    std::vector<float> mended ((std::size_t) (rows * bands)), ruined (mended.size()), truth (mended.size()), away (mended.size());
    for (int t = 0; t < rows; ++t)
        for (int b = 0; b < bands; ++b)
        {
            const auto i = (std::size_t) (t * bands + b);
            const double detail = 3.0 * std::sin (0.9 * t) * std::cos (0.7 * b) / 8.686;
            mended[i] = (float) (-2.0 + std::sin (0.05 * t));
            truth[i] = mended[i] + (float) detail;
            ruined[i] = truth[i] - (b >= 64 ? 20.0f / 8.686f : 0.0f) + (b >= 100 ? (float) ((20.0 + 12.0 * std::sin (2.1 * t + b)) / 8.686) : 0.0f);
            away[i] = b >= 100 ? 20.0f : 1.0f;
        }
    const auto far = [&] (const std::vector<float>& x, int from, int to) {
        double sum = 0.0;
        for (int t = 0; t < rows; ++t)
            for (int b = from; b < to; ++b)
                sum += 8.686 * std::abs (x[(std::size_t) (t * bands + b)] - truth[(std::size_t) (t * bands + b)]) / (rows * (to - from));
        return sum;
    };
    const auto put = [&] (double dB) { // the two together, as the last step of the way leaves them
        const auto h = healthOf (ruined, mended, away, dB);
        auto x = mended;
        for (std::size_t i = 0; i < h.stays.size(); ++i)
            x[i] += h.stays[i] * (ruined[i] - x[i] - h.colour[i % (std::size_t) bands] / 8.686f);
        return x;
    };
    auto y = put (7.0);
    CHECK (far (y, 4, 60) < 0.05 * far (mended, 4, 60));   // the detail is back
    CHECK (std::abs (far (y, 70, 94) - 4.0) < 0.1);        // and without the microphone, but for 4 dB of which nobody is sure
    const auto h = healthOf (ruined, mended, away, 7.0);
    CHECK (std::all_of (h.colour.begin(), h.colour.begin() + 58, [] (float c) { return c == 0.0f; }));
    CHECK (std::abs (h.colour[80] + 16.0f) < 0.2f);
    // On a consonant 2.8 times as many dB are forgiven.
    std::vector<float> hiss ((std::size_t) rows, 0.0f), five (away.size(), 5.0f);
    hiss[10] = 1.0f;
    const auto g = healthOf (ruined, mended, five, 2.5, hiss);
    CHECK (std::abs (g.stays[9 * bands] - 1.0f / 17.0f) < 1.0e-4f);
    CHECK (std::abs (g.stays[10 * bands] - 1.0f / (1.0f + (float) std::pow (5.0 / 7.0, 4.0))) < 1.0e-4f);
    CHECK (far (y, 104, 128) < 1.1 * far (mended, 104, 128)); // the noise is not
    CHECK (put (0.0) == mended);
}

TEST_CASE ("The wave of a recording stays where it is healthy", "[large][natural]")
{
    // The old sound: a note of 500 Hz. The new one: the same note half a turn away, and a high one of 9 kHz that the old recording lacks.
    constexpr int rows = 60, bands = 128;
    std::vector<float> old ((std::size_t) rows * 512), made (old.size());
    for (std::size_t i = 0; i < old.size(); ++i)
    {
        old[i] = (float) (0.2 * std::sin (6.283185307 * 500.0 * (double) i / 44100.0));
        made[i] = -old[i] + (float) (0.1 * std::sin (6.283185307 * 9000.0 * (double) i / 44100.0));
    }
    const auto differs = [] (const std::vector<float>& x, const std::vector<float>& y, std::size_t edge = 0) {
        double most = 0.0;
        for (std::size_t i = edge; i + edge < x.size(); ++i)
            most = std::max (most, (double) std::abs (x[i] - y[i]));
        return most;
    };
    Health all, none, low;
    all.stays.assign ((std::size_t) (rows * bands), 1.0f);
    none.stays.assign (all.stays.size(), 0.0f);
    low.stays = all.stays;
    const auto& middles = middlesForSound();
    CHECK (middles[0] > 0.0);
    CHECK (std::is_sorted (middles.begin(), middles.end()));
    for (std::size_t i = 0; i < low.stays.size(); ++i)
        low.stays[i] = middles[i % (std::size_t) bands] < 4000.0 ? 1.0f : 0.0f;
    auto y = made;
    splice (old, y, all);
    CHECK (differs (y, old) < 1.0e-4); // a healthy recording is itself, to the last bits
    y = made;
    splice (old, y, none);
    CHECK (differs (y, made) < 1.0e-4);
    y = made;
    splice (old, y, low);
    auto both = old;
    for (std::size_t i = 0; i < both.size(); ++i)
        both[i] += made[i] + old[i];
    CHECK (differs (y, both, 2048) < 2.0e-3); // his own note, and the highs that were missing; at the ends a note that is cut off has highs of its own
    all.colour.fill (6.0f);
    y = made;
    splice (old, y, all);
    CHECK (std::abs (y[10000] / old[10000] - 0.5012f) < 1.0e-3f); // without what the microphone has added
}

TEST_CASE ("The print of a ruined voice is healed as in the laboratory", "[large][natural]")
{
    std::array<float, 192> who {};
    for (std::size_t i = 0; i < who.size(); ++i)
        who[i] = (float) std::sin (0.7 * (double) i);
    const auto h = healedOf (who);
    const std::array<std::pair<std::size_t, float>, 5> want { { { 0, -0.3161f }, { 1, 0.1568f }, { 50, 0.1151f }, { 100, 1.2211f }, { 191, -0.3181f } } };
    for (const auto& [i, v] : want)
    {
        INFO (i);
        CHECK (std::abs (h[i] - v) < 0.01f);
    }
    double size = 0.0;
    for (const auto v : h)
        size += std::abs (v);
    CHECK (std::abs (size - 87.98) < 0.2);
}

TEST_CASE ("A b keeps its voice, a p has none, and a breath is not sung", "[large][natural]")
{
    // A voice at 150 Hz that closes three times for 80 ms: with voice in the closure, without any, and with a hiss.
    std::vector<float> slow (32000, 0.0f), hz (201, 150.0f);
    for (std::size_t i = 0; i < slow.size(); ++i)
    {
        const double t = (double) i / 16000.0, p = 6.283185307179586 * 150.0 * t;
        const bool b = t > 0.5 && t < 0.58, none = t > 1.0 && t < 1.08, hiss = t > 1.5 && t < 1.58;
        double v = 0.0;
        for (int k = 1; k < 20; ++k)
            v += std::sin (k * p) / k;
        slow[i] = (float) (none ? 0.0 : hiss ? 0.03 * std::sin (1.0e4 * std::sin (3.0e3 * t)) : b ? 0.02 * std::sin (p) : 0.2 * v);
    }
    for (const int at : { 50, 100, 150 })
        std::fill (hz.begin() + at, hz.begin() + at + 8, 0.0f);
    const auto f = bridgedOf (hz, slow);
    const auto voiced = [&] (int at) { return std::count_if (f.begin() + at + 2, f.begin() + at + 6, [] (float v) { return v > 1.0f; }); };
    CHECK (voiced (50) == 4);
    CHECK (std::abs (f[54] - 150.0f) < 0.5f);
    CHECK (voiced (100) == 0);
    CHECK (voiced (150) == 0);
    auto far = hz; // a gap of a quarter of a second is a pause
    std::fill (far.begin() + 40, far.begin() + 65, 0.0f);
    CHECK (bridgedOf (far, slow)[52] == 0.0f);
    CHECK (bridgedOf ({}, {}).empty());
}

TEST_CASE ("The way to the voice comes and goes without a step", "[large][natural]")
{
    std::vector<float> x (200, 0.0f);
    std::fill (x.begin() + 80, x.begin() + 120, 1.0f);
    const auto y = glided (x, 5.0);
    float step = 0.0f, sum = 0.0f;
    for (std::size_t i = 1; i < y.size(); ++i)
        step = std::max (step, std::abs (y[i] - y[i - 1]));
    for (const auto v : y)
        sum += v;
    CHECK (step < 0.09f);                      // it was 1
    CHECK (std::abs (sum - 40.0f) < 0.01f);    // as much of it as before
    CHECK (y[100] > 0.999f);
    CHECK (std::abs (y[79] - 0.46f) < 0.02f);
    CHECK (y[10] == 0.0f);
    CHECK (glided (x, 0.0) == x);
    CHECK (glided ({}, 5.0).empty());
    CHECK (std::abs (glided (std::vector<float> (12, 0.7f), 5.0)[0] - 0.7f) < 1.0e-6f); // the ends go on
}

TEST_CASE ("No burst louder than the performer's own", "[large][natural]")
{
    // A voice at 200 Hz that pauses from 1 to 2 s. In the pause the performer's lips click softly at 1.3 s; the conversion clicks ten times as loud there, and at 1.6 s where he does nothing. At 0.5 s
    // both have the same burst.
    const int n = 3 * 44100;
    std::vector<float> a ((std::size_t) n), y;
    std::uint32_t seed = 3;
    const auto noise = [&seed] { seed = seed * 1664525u + 1013904223u; return (double) seed / 2147483648.0 - 1.0; };
    for (int i = 0; i < n; ++i)
    {
        const double t = i / 44100.0;
        a[(std::size_t) i] = (float) (1.0e-4 * noise() + (t < 1.0 || t > 2.0 ? 0.2 * std::sin (6.283185307179586 * 200.0 * t) : 0.0));
    }
    y = a;
    const auto burst = [&noise] (std::vector<float>& x, double at, double size) {
        for (int i = 0; i < 130; ++i)
            x[(std::size_t) (at * 44100.0) + (std::size_t) i] += (float) (size * noise() * std::exp (-i / 40.0));
    };
    burst (a, 1.3, 0.004);
    burst (y, 1.3, 0.04);
    burst (y, 1.6, 0.04);
    auto both = a;
    burst (both, 0.5, 0.05);
    a = both;
    burst (y, 0.5, 0.05);
    const auto peak = [] (const std::vector<float>& x, double at) {
        double most = 0.0;
        for (auto i = (std::size_t) ((at - 0.001) * 44100.0); i < (std::size_t) ((at + 0.004) * 44100.0); ++i)
            most = std::max (most, (double) std::abs (x[i]));
        return most;
    };
    auto z = y;
    clicks (a, z);
    CHECK (peak (z, 1.3) < 0.012);
    CHECK (peak (z, 1.3) > 0.002);
    CHECK (peak (z, 1.6) < 0.004);
    double apart = 0.0, there = 0.0;
    for (std::size_t i = 0; i < z.size(); ++i)
        if (const double t = (double) i / 44100.0; t > 0.05 && t < 0.95)
            apart = std::max (apart, (double) std::abs (z[i] - y[i]));
        else if (t > 2.1 && t < 2.9)
            there = std::max (there, (double) std::abs (z[i] - y[i]));
    CHECK (apart < 0.02);   // his own burst stays, to a little
    CHECK (there < 1.0e-5); // and so does the voice
    auto same = a;
    clicks (a, same);
    CHECK (same == a);
}

TEST_CASE ("A held note gets as much breath as the performer has, and no more", "[large][natural]")
{
    // One note at 250 Hz, whose period is a whole number of samples at 16 kHz. The performer has noise above 1.5 kHz, as strong as his harmonics; the conversion has none, or as much.
    const int n = 2 * 44100;
    std::uint32_t seed = 5;
    const auto noise = [&seed] { seed = seed * 1664525u + 1013904223u; return (double) seed / 2147483648.0 - 1.0; };
    const auto note = [&] (double breath) {
        std::vector<float> x ((std::size_t) n);
        double before = 0.0;
        for (int i = 0; i < n; ++i)
        {
            double v = 0.0;
            for (int k = 1; k <= 40; ++k)
                v += std::sin (6.283185307179586 * 250.0 * k * i / 44100.0 + 0.7 * k * k) / std::sqrt ((double) k);
            const double w = noise(), sharp = w - before; // little below, more above
            before = w;
            x[(std::size_t) i] = (float) (0.05 * v + breath * 0.17 * sharp);
        }
        return x;
    };
    const auto like = [] (const std::vector<float>& x, int region) {
        const int rows = (int) (x.size() / 512);
        const auto v = mouthOf (resample ({ x.begin(), x.begin() + rows * 512 }, 44100.0, 16000.0), rows);
        double sum = 0.0;
        for (int t = 10; t < rows - 10; ++t)
            sum += v[(std::size_t) (t * kMouth + kMouth - 3 + region)] / (rows - 20);
        return sum;
    };
    const auto power = [] (const std::vector<float>& x) { return std::inner_product (x.begin(), x.end(), x.begin(), 0.0); };
    const auto performer = note (1.0), clean = note (0.0);
    REQUIRE (like (clean, 2) > 0.95);
    REQUIRE (like (performer, 2) < 0.75);
    auto y = clean;
    breathe (performer, y, 1.0);
    CHECK (std::abs (like (y, 2) - like (performer, 2)) < 0.08);
    CHECK (std::abs (like (y, 1) - like (performer, 1)) < 0.08);
    CHECK (std::abs (10.0 * std::log10 (power (y) / power (clean))) < 0.2);
    CHECK (std::abs (like (y, 0) - like (clean, 0)) < 0.02); // nothing changes below
    auto same = clean;
    breathe (performer, same, 0.0);
    CHECK (same == clean);
    auto enough = performer; // breathy enough already
    breathe (clean, enough, 1.0);
    double apart = 0.0;
    for (std::size_t i = 1000; i + 1000 < enough.size(); ++i)
        apart = std::max (apart, (double) std::abs (enough[i] - performer[i]));
    CHECK (apart < 1.0e-3);
}

TEST_CASE ("In a pause the room stays, and what dies away may do so", "[large][natural]")
{
    // The performer is silent from 1 to 2 s. The conversion has a room 45 dB down all the time, a tail after 1 s, and a click at 1.6 s that nobody made.
    const int n = 3 * 44100;
    std::vector<float> a ((std::size_t) n), y ((std::size_t) n);
    std::uint32_t seed = 1;
    const auto noise = [&seed] { seed = seed * 1664525u + 1013904223u; return (double) seed / 2147483648.0 - 1.0; };
    for (int i = 0; i < n; ++i)
    {
        const double t = i / 44100.0, tone = std::sin (6.283185307179586 * 200.0 * t);
        const bool pause = t >= 1.0 && t < 2.0;
        a[(std::size_t) i] = (float) (pause ? 0.0 : 0.2 * tone);
        y[(std::size_t) i] = (float) (0.0014 * noise() + (pause ? 0.2 * tone * std::pow (10.0, -(t - 1.0) * 60.0 / 0.5 / 20.0) : 0.2 * tone) + (t > 1.6 && t < 1.63 ? 0.05 * noise() : 0.0));
    }
    CHECK (std::abs (roomOf (y, 44100.0) + 44.0) < 3.0);
    const auto level = [] (const std::vector<float>& x, double from, double to) {
        double e = 0.0;
        for (auto i = (std::size_t) (from * 44100.0); i < (std::size_t) (to * 44100.0); ++i)
            e += (double) x[i] * x[i];
        return 10.0 * std::log10 (e / ((to - from) * 44100.0) + 1.0e-12);
    };
    auto z = y;
    hush (a, z, -45.0);
    CHECK (std::abs (level (z, 1.8, 1.95) - level (y, 1.8, 1.95)) < 1.0); // the room
    CHECK (level (z, 1.05, 1.1) - level (y, 1.05, 1.1) > -3.0);           // the tail
    CHECK (level (z, 1.605, 1.625) < level (y, 1.605, 1.625) - 12.0);     // the click
    CHECK (std::abs (level (z, 0.2, 0.8) - level (y, 0.2, 0.8)) < 0.01);
}

TEST_CASE ("The window shows the mouth as the laboratory shows it", "[large][natural]")
{
    // Two seconds of a voice made of formulas: a pitch that swings, a formant that moves, a pause. Numbers: ML/zvista/mouth.py.
    constexpr int n = 32000, rows = 172;
    std::vector<float> x ((std::size_t) n);
    double phase = 0.0;
    for (int i = 0; i < n; ++i)
    {
        const double t = i / 16000.0, f = 150.0 * std::exp2 (0.15 * std::sin (6.283185307179586 * 1.1 * t)), form = 600.0 + 400.0 * std::sin (6.283185307179586 * 1.7 * t);
        phase += f / 16000.0;
        double v = 0.02 * std::sin (1.0e4 * std::sin (3.0e3 * t));
        for (int k = 1; k < 45; ++k)
            v += std::sin (k * 6.283185307179586 * phase) / k * std::exp (-(k * f - form) / 700.0 * (k * f - form) / 700.0);
        x[(std::size_t) i] = i >= 12000 && i < 13600 ? 0.0f : (float) (0.2 * v * (0.55 + 0.45 * std::sin (6.283185307179586 * 2.3 * t)));
    }
    REQUIRE (std::abs (x[5000] + 0.0028629776f) < 1.0e-6f);
    const auto v = mouthOf (x, rows);
    REQUIRE (v.size() == (std::size_t) (rows * kMouth));
    const std::array<int, 10> at { 0, 1, 5, 16, 18, 33, 47, 48, 49, 50 };
    const std::array<std::pair<int, std::array<float, 10>>, 3> want { { { 20, { -0.073f, 0.182f, 0.373f, -0.131f, -0.737f, 0.108f, -0.248f, 0.998f, 0.891f, 0.068f } },
                                                                       { 90, { 0.36f, 0.048f, -1.202f, 0.31f, 1.716f, -0.031f, 0.403f, 0.997f, 0.062f, 0.104f } },
                                                                       { 140, { -1.904f, 0.159f, 0.832f, -1.93f, 0.992f, 0.144f, -0.164f, 0.996f, 0.232f, 0.044f } } } };
    for (const auto& [row, numbers] : want)
        for (std::size_t c = 0; c < at.size(); ++c)
        {
            INFO (row << " " << at[c]);
            CHECK (std::abs (v[(std::size_t) (row * kMouth + at[c])] - numbers[c]) < (at[c] < 48 ? 0.01f : 0.03f));
        }
    double shapes = 0.0, breath = 0.0;
    for (std::size_t i = 0; i < v.size(); ++i)
        (i % (std::size_t) kMouth < 48 ? shapes : breath) += i % (std::size_t) kMouth < 48 ? std::abs (v[i]) : v[i];
    CHECK (std::abs (shapes - 3853.0) < 10.0);
    CHECK (std::abs (breath - 275.4) < 3.0);
    CHECK (mouthOf ({}, 5) == std::vector<float> ((std::size_t) (5 * kMouth), 0.0f));
}

TEST_CASE ("Between two verses there is nothing to work out", "[large][natural]")
{
    // A minute: sound from 3 to 9 s, from 9.8 to 15 s, from 40 to 41 s, and from 50 s on; elsewhere the noise of a room 60 dB below.
    const int rows = (int) (60.0 * 44100.0 / 512.0);
    std::vector<float> calm (3000, -82.0f);
    for (const auto& [a, b] : { std::pair { 3.0, 9.0 }, { 9.8, 15.0 }, { 40.0, 41.0 }, { 50.0, 60.0 } })
        std::fill (calm.begin() + (int) (a * 50.0), calm.begin() + (int) (b * 50.0), -22.0f);
    const auto p = phrasesOf (calm, rows, 856);
    const auto seconds = [] (int row) { return row * 512.0 / 44100.0; };
    double worked = 0.0;
    for (const auto& [a, b] : p)
    {
        CHECK (b - a <= 856);
        worked += seconds (b - a);
    }
    CHECK ((worked > 22.2 && worked < 25.5)); // of sixty
    REQUIRE (p.size() >= 4);
    CHECK (std::abs (seconds (p.front().first) - 2.75) < 0.05);
    CHECK (p.back().second == rows);
    // Every sound lies in a phrase.
    for (int t = 0; t < rows; ++t)
        if (calm[std::min<std::size_t> ((std::size_t) (seconds (t) * 50.0), calm.size() - 1)] > -30.0f)
            REQUIRE (std::any_of (p.begin(), p.end(), [t] (const auto& q) { return t >= q.first && t < q.second; }));
}

TEST_CASE ("Of several attempts every phrase keeps the one that says its words best", "[large][natural]")
{
    // Three seconds: words that turn slowly; the first attempt garbles the first half, the second one the other half, the third everything a little.
    const int rows = 150, width = 768, frames = 258;
    std::vector<float> words ((std::size_t) (rows * width)), slow ((std::size_t) rows * 320, 0.1f);
    for (int t = 0; t < rows; ++t)
        for (int i = 0; i < width; ++i)
            words[(std::size_t) (t * width + i)] = std::sin (0.13f * (float) t * (float) (i % 7 + 1) + (float) i);
    std::vector<std::vector<float>> made (3, words);
    const auto garble = [&] (std::vector<float>& w, int from, int to, float much) {
        for (int t = from; t < to; ++t)
            for (int i = 0; i < width; ++i)
                w[(std::size_t) (t * width + i)] += much * std::sin (1.7f * (float) i + 0.9f * (float) t);
    };
    garble (made[0], 0, 70, 1.0f);
    garble (made[1], 80, rows, 1.0f);
    garble (made[2], 0, rows, 0.4f);
    const std::vector<std::pair<int, int>> phrases { { 0, 137 }, { 121, frames } };
    const auto chosen = closestOf (words, made, slow, phrases);
    CHECK (chosen == std::vector<int> { 1, 0 });
    // What is said in the performer's pauses does not count.
    auto still = made;
    garble (still[1], 0, 20, 3.0f);
    auto quiet = slow;
    std::fill (quiet.begin(), quiet.begin() + 20 * 320, 0.0f);
    CHECK (closestOf (words, still, quiet, phrases) == chosen);
    CHECK (closestOf (words, still, slow, phrases)[0] != 1);

    // Two sounds, one passing into the other within the lap and nowhere else.
    const std::vector<std::vector<float>> sounds { std::vector<float> ((std::size_t) frames * 512, 1.0f), std::vector<float> ((std::size_t) frames * 512, -1.0f) };
    const auto y = joined (sounds, phrases, { 1, 0 });
    REQUIRE (y.size() == sounds[0].size());
    CHECK (y[121 * 512 - 1] == -1.0f);
    CHECK (y[137 * 512] == 1.0f);
    CHECK (std::abs (y[129 * 512]) < 0.01f);
    CHECK (joined (sounds, phrases, { 0, 0 }) == sounds[0]);
}

TEST_CASE ("A vibrato pulses in loudness too", "[large][natural]")
{
    // The performer's held note swells and fades six times a second by 3 dB; the conversion stands still.
    std::vector<float> a (4 * 44100), y (a.size());
    for (std::size_t i = 0; i < a.size(); ++i)
    {
        const double t = (double) i / 44100.0, note = 0.2 * std::sin (6.283185307179586 * 300.0 * t);
        a[i] = (float) (note * std::pow (10.0, 3.0 * std::sin (6.283185307179586 * 6.0 * t) / 20.0));
        y[i] = (float) note;
    }
    const auto pulse = [] (const std::vector<float>& x) { // the swing at 6 Hz, dB
        double c = 0.0, d = 0.0;
        int n = 0;
        for (std::size_t from = 44100; from + 441 < 3 * 44100; from += 441, ++n)
        {
            double e = 1.0e-12;
            for (std::size_t i = from; i < from + 441; ++i)
                e += (double) x[i] * x[i] / 441.0;
            const double v = 10.0 * std::log10 (e), p = 6.283185307179586 * 6.0 * (double) (from + 220) / 44100.0;
            c += v * std::cos (p);
            d += v * std::sin (p);
        }
        return 2.0 * std::sqrt (c * c + d * d) / n;
    };
    auto close = y, far = y;
    swell (a, close, 1.0, 0.025);
    swell (a, far, 1.0, 0.08);
    CHECK (std::abs (pulse (a) - 3.0) < 0.1);
    CHECK (pulse (close) > 1.6);
    CHECK (pulse (far) < 0.4);
}

TEST_CASE ("The performer's swells come back on the conversion", "[large][natural]")
{
    std::vector<float> flat (88200), a (flat.size());
    for (std::size_t i = 0; i < flat.size(); ++i)
    {
        flat[i] = 0.3f * (float) std::sin (kTurn * 220.0 * (double) i / 44100.0);
        a[i] = flat[i] * (float) std::pow (10.0, 6.0 * std::sin (kTurn * 0.8 * (double) i / 44100.0) / 20.0);
    }
    auto y = flat;
    swell (a, y, 1.0);
    const auto gain = [&] (std::size_t at) {
        double u = 0.0, v = 0.0;
        for (std::size_t i = at - 100; i < at + 101; ++i)
        {
            u += (double) y[i] * y[i];
            v += (double) flat[i] * flat[i];
        }
        return 10.0 * std::log10 (u / v);
    };
    CHECK (gain (11000) == Approx (3.97).margin (0.15));
    CHECK (gain (13781) == Approx (4.227).margin (0.15));
    CHECK (gain (41000) == Approx (-6.299).margin (0.15));
    CHECK (gain (60000) == Approx (1.743).margin (0.15));
    auto same = flat;
    swell (a, same, 0.0);
    CHECK (same == flat);
}

TEST_CASE ("The conversion gets the mean colour of the voice", "[large][natural]")
{
    const auto tones = [] (double tilt) {
        std::vector<float> x (88200, 0.0f);
        for (int k = 1; k < 100; ++k)
            for (std::size_t i = 0; i < x.size(); ++i)
                x[i] += (float) (0.1 * std::sin (kTurn * 200.0 * k * (double) i / 44100.0) * std::pow (k, -tilt));
        return x;
    };
    const auto bright = tones (1.0), dull = tones (1.6);
    const auto c = coloursOf (bright);
    CHECK (c[3] == Approx (19.604).margin (0.02));
    CHECK (c[10] == Approx (5.721).margin (0.02));
    CHECK (c[20] == Approx (-3.966).margin (0.02));
    CHECK (c[27] == Approx (-11.692).margin (0.02));
    const auto gain = [&dull] (const std::vector<float>& y, double hz) {
        double ar = 0.0, ai = 0.0, br = 0.0, bi = 0.0;
        for (std::size_t i = 4410; i < y.size() - 4410; ++i)
        {
            const double p = kTurn * hz * (double) i / 44100.0, u = std::cos (p), v = std::sin (p);
            ar += u * y[i], ai += v * y[i], br += u * dull[i], bi += v * dull[i];
        }
        return 10.0 * std::log10 ((ar * ar + ai * ai) / (br * br + bi * bi));
    };
    auto y = dull;
    tone (y, c, 0.8, false);
    CHECK (gain (y, 200.0) == Approx (-0.564).margin (0.15));
    CHECK (gain (y, 1000.0) == Approx (5.018).margin (0.15));
    CHECK (gain (y, 4000.0) == Approx (5.11).margin (0.15));
    CHECK (gain (y, 12000.0) == Approx (5.102).margin (0.15));
    y = dull;
    tone (y, c, 0.8, true);
    CHECK (gain (y, 200.0) == Approx (-0.146).margin (0.15));
    CHECK (gain (y, 4000.0) == Approx (5.842).margin (0.15));
    y = dull;
    tone (y, c, 0.0, false);
    CHECK (y == dull);
}

TEST_CASE ("What was heard of a voice is kept, and believed only when it is whole", "[large][natural]")
{
    const auto file = std::filesystem::temp_directory_path() / "zygote_natural_test.heard";
    NaturalVoice v, w;
    v.heard.slow = glide();
    v.heard.words.assign (Heard::kWords * 7, 0.25f);
    v.heard.hz = melody (told, 1);
    v.heard.sure.assign (v.heard.hz.size(), 0.75f);
    v.heard.look.frames = 3;
    v.heard.look.rows.assign (3 * 128, -4.5f);
    v.who[17] = 1.5f;
    v.colours[5] = -20.25;
    REQUIRE (v.store (file, "this key"));
    REQUIRE (NaturalVoice::load (file, "this key", w));
    CHECK ((w.heard.slow == v.heard.slow && w.heard.words == v.heard.words && w.heard.hz == v.heard.hz && w.heard.sure == v.heard.sure && w.heard.look.rows == v.heard.look.rows));
    CHECK ((w.heard.look.frames == 3 && w.heard.look.bands == 128 && w.who == v.who && w.colours == v.colours));
    CHECK_FALSE (NaturalVoice::load (file, "that key", w));
    CHECK_FALSE (NaturalVoice::load (file.string() + " not there", "this key", w));
    const auto size = std::filesystem::file_size (file);
    {
        std::fstream f (file, std::ios::binary | std::ios::in | std::ios::out);
        f.seekp ((std::streamoff) (size / 2));
        f.put (77);
    }
    CHECK_FALSE (NaturalVoice::load (file, "this key", w)); // one byte is another
    REQUIRE (v.store (file, "this key"));
    std::filesystem::resize_file (file, size - 9);
    CHECK_FALSE (NaturalVoice::load (file, "this key", w)); // cut short
    std::filesystem::remove (file);
    const LargeNets nets ({ "none", "none", -1, 1 });
    CHECK (NaturalVoice::keyFor (nets, { 1.0f, 2.0f }) != NaturalVoice::keyFor (nets, { 1.0f, 2.5f }));
}

TEST_CASE ("Without its networks the natural engine says so", "[large][natural]")
{
    LargeNets nets ({ "no such library.dll", "no such folder", -1, 1 });
    NaturalVoice v;
    std::string error;
    CHECK_FALSE (NaturalVoice::make (nets, std::vector<float> (100), v, nullptr, error));
    CHECK (error.find ("second") != std::string::npos);
    error.clear();
    CHECK_FALSE (NaturalVoice::make (nets, std::vector<float> (88200, 0.1f), v, nullptr, error));
    CHECK (error.find ("not installed") != std::string::npos);
}
