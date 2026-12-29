// The frame of the live engine: a thread of its own on which something works a moment at a time, and the thread of the host, which never waits (Large/LiveStream.h).
#include "Large/LiveStream.h"
#include "Large/Signal.h"
#include "Support/AllocationCounter.h"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <random>
#include <thread>

using namespace zygote::large;
using Catch::Approx;

namespace
{
constexpr double kTurn = 6.283185307179586;

/** Three tones that swell. */
double tune (double t) { return (0.3 * std::sin (kTurn * 220.0 * t) + 0.2 * std::sin (kTurn * 1730.0 * t + 1.0) + 0.1 * std::sin (kTurn * 6100.0 * t)) * (0.6 + 0.4 * std::sin (kTurn * 1.3 * t)); }

std::vector<float> tuneAt (double rate, double seconds)
{
    std::vector<float> x ((std::size_t) (rate * seconds));
    for (std::size_t i = 0; i < x.size(); ++i)
        x[i] = (float) tune ((double) i / rate);
    return x;
}

/** Says what it has heard, `gain` times; it wants to know 3000 samples more, and can be slow or break. */
struct Echo final : Moments
{
    double seconds = 0.0; // of work for one step
    int breaksAfter = -1;
    std::atomic<int>* resets = nullptr;
    std::atomic<bool>* slow = nullptr;
    double rate() const override { return 44100.0; }
    int step() const override { return 2048; }
    int reach() const override { return 3000; }
    bool next (const float* heard, float* said, std::string& error) override
    {
        if (breaksAfter >= 0 && breaksAfter-- == 0)
            return error = "The card is gone.", false;
        if (seconds > 0.0 && (slow == nullptr || slow->load()))
            std::this_thread::sleep_for (std::chrono::duration<double> (seconds));
        std::copy_n (heard, step(), said);
        return true;
    }
    void reset() override
    {
        if (resets != nullptr)
            ++*resets;
    }
};

/** The largest difference between y and the tune as much later as the stream says, from sample `from` on. */
double difference (const std::vector<float>& y, double rate, int late, std::size_t from)
{
    double worst = 0.0;
    for (std::size_t i = from; i < y.size(); ++i)
        worst = std::max (worst, std::abs (y[i] - tune (((double) i - late) / rate)));
    return worst;
}
} // namespace

TEST_CASE ("A sound that never ends keeps its time and its shape at another rate", "[live]")
{
    const double from = GENERATE (44100.0, 48000.0, 96000.0), to = GENERATE (16000.0, 44100.0, 48000.0);
    const auto x = tuneAt (from, 0.6);
    Resampler r;
    r.prepare (from, to);
    std::vector<float> y;
    for (std::size_t at = 0, n = 1; at < x.size(); at += n, n = n % 700 + 97) // pieces of any length
        r.add (x.data() + at, std::min (n, x.size() - at), y);
    INFO (from << " to " << to);
    CHECK ((double) y.size() / to == Approx (0.6 - r.reach() / from).margin (3.0 / to));
    double worst = 0.0;
    for (std::size_t i = (std::size_t) (0.02 * to); i < y.size(); ++i)
        worst = std::max (worst, std::abs (y[i] - tune ((double) i / to)));
    CHECK (worst < 2.0e-3); // sample 0 stays sample 0
    std::vector<float> again;
    r.reset();
    r.add (x.data(), x.size(), again);
    CHECK (again.size() == y.size());
    CHECK (std::equal (again.begin(), again.end(), y.begin()));
}

TEST_CASE ("What is said comes exactly as late as the plug-in tells the host", "[live]")
{
    const double rate = GENERATE (44100.0, 48000.0, 96000.0);
    const int block = GENERATE (64, 480, 5000);
    const auto x = tuneAt (rate, 1.5);
    LiveStream s;
    s.start (rate, std::make_unique<Echo>(), 0.05);
    INFO (rate << " Hz, blocks of " << block);
    CHECK ((double) s.latency() / rate == Approx ((2048 + 3000) / 44100.0 + 0.05).margin (0.004));
    std::vector<float> y (x.size());
    for (std::size_t at = 0; at < x.size(); at += (std::size_t) block)
        s.process (x.data() + at, y.data() + at, (int) std::min (x.size() - at, (std::size_t) block), true); // the host waits: a render to a file
    CHECK (difference (y, rate, s.latency(), (std::size_t) s.latency() + (std::size_t) (0.03 * rate)) < 4.0e-3);
    CHECK (std::all_of (y.begin(), y.begin() + s.latency(), [] (float v) { return v == 0.0f; }));
    CHECK (s.missed() == 0);
    CHECK (s.problem().empty());
}

TEST_CASE ("A computer that is too slow leaves gaps, never the original, and finds its place again", "[live]")
{
    constexpr double kRate = 48000.0;
    std::atomic<bool> slow { true };
    std::atomic<int> resets { 0 };
    auto e = std::make_unique<Echo>();
    e->seconds = 0.12; // for 46 ms of sound
    e->slow = &slow;
    e->resets = &resets;
    LiveStream s;
    s.start (kRate, std::move (e), 0.03);
    const auto x = tuneAt (kRate, 3.0);
    std::vector<float> y (x.size());
    constexpr int kBlock = 480;
    const auto began = std::chrono::steady_clock::now();
    std::size_t at = 0;
    const auto play = [&] (double until, bool patient) {
        for (; at + kBlock <= x.size() && (double) at / kRate < until; at += kBlock)
        {
            s.process (x.data() + at, y.data() + at, kBlock, patient);
            if (! patient)
                std::this_thread::sleep_until (began + std::chrono::duration<double> ((double) (at + kBlock) / kRate));
        }
    };
    play (1.2, false);
    CHECK (s.missed() > (std::int64_t) (0.2 * kRate));
    CHECK (s.load() > 1.5);
    CHECK (resets >= 2); // it has begun again instead of running after what is lost
    for (std::size_t i = 0; i < at; ++i) // what is there is right or on its way to silence, and never louder than what was sung
        CHECK_FALSE (std::abs (y[i]) > 0.62f);
    slow = false;
    play (3.0, true);
    CHECK (difference (y, kRate, s.latency(), (std::size_t) (2.0 * kRate)) < 4.0e-3);
}

TEST_CASE ("When the networks break the stream falls silent and says why", "[live]")
{
    auto e = std::make_unique<Echo>();
    e->breaksAfter = 3;
    LiveStream s;
    s.start (48000.0, std::move (e), 0.02);
    const auto x = tuneAt (48000.0, 1.0);
    std::vector<float> y (x.size());
    for (std::size_t at = 0; at < x.size(); at += 480)
        s.process (x.data() + at, y.data() + at, 480, true); // and nobody waits for ever
    CHECK (s.problem() == "The card is gone.");
    CHECK (std::all_of (y.end() - 24000, y.end(), [] (float v) { return v == 0.0f; }));
    // Started anew it works again.
    s.start (48000.0, std::make_unique<Echo>(), 0.02);
    CHECK (s.problem().empty());
    for (std::size_t at = 0; at < x.size(); at += 480)
        s.process (x.data() + at, y.data() + at, 480, true);
    CHECK (difference (y, 48000.0, s.latency(), 24000) < 4.0e-3);
}

TEST_CASE ("After a jump nothing of what was before is heard", "[live]")
{
    std::atomic<int> resets { 0 };
    auto e = std::make_unique<Echo>();
    e->resets = &resets;
    LiveStream s;
    s.start (48000.0, std::move (e), 0.02);
    const std::vector<float> loud (48000, 0.5f), quiet (48000, 0.0f);
    std::vector<float> y (48000);
    for (std::size_t at = 0; at < y.size(); at += 480)
        s.process (loud.data() + at, y.data() + at, 480, true);
    CHECK (y.back() == Approx (0.5f).margin (0.01));
    const int before = resets;
    s.reset();
    for (std::size_t at = 0; at < y.size(); at += 480)
        s.process (quiet.data() + at, y.data() + at, 480, true);
    CHECK (resets == before + 1);
    CHECK (std::all_of (y.begin() + 480, y.end(), [] (float v) { return std::abs (v) < 1.0e-6f; })); // five milliseconds to fall silent
}

TEST_CASE ("The thread of the host takes no memory", "[live]")
{
    LiveStream s;
    s.start (48000.0, std::make_unique<Echo>(), 0.02);
    const auto x = tuneAt (48000.0, 0.5);
    std::vector<float> y (x.size());
    std::size_t taken = 0;
    {
        const zygote::test::ScopedAllocationCounter counter;
        for (std::size_t at = 0; at < x.size(); at += 480)
            s.process (x.data() + at, y.data() + at, 480, false);
        taken = counter.allocations();
    }
    CHECK (taken == 0);
}

TEST_CASE ("What is worked out only once is what it would be if it were worked out anew", "[live]")
{
    // A voice of a kind: a gliding hum with noise, louder and softer, 44 seconds.
    std::mt19937 dice (3);
    std::normal_distribution<float> noise;
    std::vector<float> x (16000 * 44);
    double phase = 0.0;
    for (std::size_t i = 0; i < x.size(); ++i)
    {
        const double t = (double) i / 16000.0;
        phase += (140.0 + 60.0 * std::sin (1.3 * t)) / 16000.0;
        const double loud = std::max (0.0, std::sin (2.1 * t)) * (t > 20.0 ? 0.3 : 1.0);
        x[i] = (float) (loud * (0.3 * std::sin (6.283185307179586 * phase) + 0.15 * std::sin (6.283185307179586 * 3.0 * phase)) + 0.02 * loud * noise (dice) + 1.0e-4 * noise (dice));
    }
    WordsAgain again;
    std::int64_t start = 0;
    for (std::size_t have = 1500; have < x.size(); have += have < 20000 ? 2229 : 41999)
    {
        start = std::max (start, ((std::int64_t) have - 480000 + 319) / 320 * 320);
        const std::vector<float> piece (x.begin() + (std::ptrdiff_t) start, x.begin() + (std::ptrdiff_t) have);
        const auto a = again.next (piece, start), b = melForWords (piece, 0);
        INFO (have << " samples, from " << start);
        REQUIRE (a.frames == b.frames);
        REQUIRE (a.rows == b.rows);
    }

    const std::vector<float> some (x.begin(), x.begin() + 160000);
    const auto all = mouthOf (some, 860), end = mouthOf (some, 860, 44);
    REQUIRE (all.size() == end.size());
    CHECK (std::equal (all.end() - 44 * kMouth, all.end(), end.end() - 44 * kMouth));
}
