#include "DSP/Engine/VoiceEngine.h"

#include <algorithm>
#include <cmath>
#include <thread>

namespace zygote::voice
{
namespace
{
constexpr double kFade = 0.03; // seconds of a change of quality
}

int VoiceEngine::wantedPath() const noexcept
{
    return lightOf (parameters.choice (Param::Quality)) + (parameters.on (Param::RestoreOn) ? kNumQualities : 0);
}

void VoiceEngine::prepare (double sampleRate, int maxBlock, const std::array<QualitySetup, (std::size_t) kNumQualities>& setups)
{
    fs = sampleRate;
    maximum = std::clamp (maxBlock, 16, 2048); // longer blocks are done in pieces
    int longest = 0;
    for (std::size_t q = 0; q < pipelines.size(); ++q)
    {
        pipelines[q].prepare (fs, setups[q % (std::size_t) kNumQualities], q >= (std::size_t) kNumQualities);
        longest = std::max (longest, pipelines[q].latency());
    }
    const auto n = (std::size_t) maximum;
    mono.assign (n, 0.0f);
    work.assign (n, 0.0f);
    gains.assign (n, 1.0f);
    for (auto* set : { &now, &old })
        for (auto& v : *set)
            v.assign (n, 0.0f);
    for (int c = 0; c < 2; ++c)
    {
        wet[(std::size_t) c].assign (n, 0.0f);
        dryOut[c].assign (n, 0.0f);
        dry[(std::size_t) c].prepare (longest + 16);
        dryNext[(std::size_t) c].prepare (longest + 16);
    }
    dryFade.assign (n, 0.0f);
    later.prepare ((int) (0.07 * fs), (int) (0.02 * fs));
    for (auto* s : { &inputGain, &outputGain, &mix, &laneLevel, &laneLeft, &laneRight, &bypass, &match })
        s->prepare (0.02, fs);
    fadeLength = std::max (1, (int) (kFade * fs));
    for (auto& c : condition)
        c.store (Clean);
    reset();
}

void VoiceEngine::reset() noexcept
{
    active = wantedPath();
    coming = -1;
    warm = clock = 0;
    position = 0;
    for (std::size_t q = 0; q < pipelines.size(); ++q)
    {
        // What waits and is clean stays as it is; what collect() is working on it will finish.
        if (condition[q].load() == Cleaning && (int) q != active)
            continue;
        while (condition[q].load() == Cleaning)
            std::this_thread::yield(); // a millisecond at most, and only if the host resets at that very moment
        if (condition[q].load() != Clean)
            pipelines[q].reset();
        condition[q].store ((int) q == active ? AtWork : Clean);
    }
    const int l = pipelines[(std::size_t) active].latency();
    for (auto* set : { &dry, &dryNext })
        for (auto& d : *set)
        {
            d.reset();
            d.setDelay (l);
        }
    later.reset ((int) std::lround (parameters.get (Param::LayerDelay) * 0.001 * fs));
    shownLatency.store (l, std::memory_order_relaxed);
    inputGain.snap (dbToGain (parameters.get (Param::InputGain)));
    outputGain.snap (dbToGain (parameters.get (Param::OutputGain)));
    mix.snap (parameters.unit (Param::Mix));
    bypass.snap (parameters.on (Param::Bypass) ? 1.0 : 0.0);
    laneLevel.snap (0.0); // the lane rises as soon as it has something to say
    laneLeft.snap (1.0);
    laneRight.snap (1.0);
    match.snap (1.0);
    fadeAt = 0;
    wetPower = dryPower = 0.0;
    shown = {};
}

void VoiceEngine::setVoice (Slot slot, std::shared_ptr<const VoiceSet> voice)
{
    auto& s = shelves[(std::size_t) slot];
    s.wanted.store (voice.get(), std::memory_order_release);
    const auto number = offered.fetch_add (1, std::memory_order_acq_rel) + 1;
    if (s.owned != nullptr)
        retired.emplace_back (number, std::move (s.owned));
    s.owned = std::move (voice);
}

void VoiceEngine::collect()
{
    const auto done = seen.load (std::memory_order_acquire);
    retired.erase (std::remove_if (retired.begin(), retired.end(), [done] (const auto& r) { return r.first <= done; }), retired.end());
    for (std::size_t q = 0; q < pipelines.size(); ++q)
    {
        int expected = Used;
        if (condition[q].compare_exchange_strong (expected, Cleaning))
        {
            pipelines[q].reset();
            condition[q].store (Clean);
        }
    }
}

void VoiceEngine::setProfile (const KnownSource* p)
{
    if (p == nullptr)
    {
        profileAt.store (-1, std::memory_order_release);
        return;
    }
    const int next = (profileAt.load() + 1) % (int) profiles.size();
    profiles[(std::size_t) next] = *p;
    profileAt.store (next, std::memory_order_release);
}

float VoiceEngine::fadeGain (int samplesLater) const noexcept
{
    const double x = std::min (1.0, (double) (fadeAt + samplesLater) / fadeLength);
    return (float) (0.5 - 0.5 * std::cos (kPi * x));
}

void VoiceEngine::readVoices() noexcept
{
    const auto number = offered.load (std::memory_order_acquire);
    for (auto& s : shelves)
        s.used = s.wanted.load (std::memory_order_acquire);
    const auto given = [this] (Pipeline& p, int quality) {
        const bool change = parameters.on (Param::ConvertOn);
        const auto model = [&] (Slot s) { return change && shelves[(std::size_t) s].used != nullptr ? shelves[(std::size_t) s].used->model[(std::size_t) quality].get() : nullptr; };
        auto& a = p.settings.lane[0];
        a.voice = model (TargetA);
        a.second = model (TargetB);
        a.blend = parameters.unit (Param::Blend);
        a.on = true;
        a.extra = 0.0;
        auto& b = p.settings.lane[1];
        b.voice = model (Second) != nullptr ? model (Second) : a.voice;
        b.second = nullptr;
        b.blend = 0.0;
        b.on = parameters.on (Param::LayerOn) || laneLevel.current() > 1.0e-5; // until its last sound has faded
        b.extra = parameters.get (Param::LayerPitch);
        p.settings.parameters = parameters;
        p.settings.hints = offline.hints;
        p.settings.keep = offline.targets;
        p.settings.surfaces = offline.surfaces;
        const int at = profileAt.load (std::memory_order_acquire);
        p.settings.profile = at >= 0 ? &profiles[(std::size_t) at] : nullptr;
    };
    for (int q = 0; q < kPaths; ++q)
        given (pipelines[(std::size_t) q], q % kNumQualities);
    seen.store (number, std::memory_order_release);
}

void VoiceEngine::process (float* const* io, int channels, int n) noexcept
{
    readVoices();
    const int wanted = wantedPath();
    if (coming < 0 && wanted != active)
    {
        auto& c = condition[(std::size_t) wanted];
        int clean = Clean, used = Used;
        const bool ready = c.compare_exchange_strong (clean, AtWork);
        if (ready || c.compare_exchange_strong (used, AtWork)) // otherwise it is being cleaned: with the next block
        {
            if (! ready)
                pipelines[(std::size_t) wanted].reset(); // nobody calls collect(): offline
            coming = wanted;
            pipelines[(std::size_t) coming].learnFrom (pipelines[(std::size_t) active]);
            warm = pipelines[(std::size_t) coming].latency() + (int) (0.1 * fs);
            fadeAt = 0;
            for (auto& d : dryNext)
                d.setDelay (pipelines[(std::size_t) coming].latency());
        }
    }
    for (int at = 0; at < n;)
    {
        const int count = std::min (maximum, n - at);
        float* part[2] { io[0] + at, channels > 1 ? io[1] + at : nullptr };
        chunk (part, channels, count);
        at += count;
    }
}

void VoiceEngine::chunk (float* const* io, int channels, int n) noexcept
{
    const bool stereo = channels > 1;
    inputGain.setTarget (dbToGain (parameters.get (Param::InputGain)));
    double inPower = 0.0;
    float inPeak = 0.0f;
    for (int i = 0; i < n; ++i)
    {
        const double g = inputGain.next();
        gains[(std::size_t) i] = (float) g;
        for (int c = 0; c < (stereo ? 2 : 1); ++c)
        {
            const auto x = std::clamp ((float) sanitise (io[c][i]), -100.0f, 100.0f);
            io[c][i] = x;
        }
        const float m = (float) g * (stereo ? 0.5f * (io[0][i] + io[1][i]) : io[0][i]);
        mono[(std::size_t) i] = m;
        inPower += (double) m * m;
        inPeak = std::max (inPeak, std::abs (m));
    }

    const auto run = [&] (int quality, std::array<std::vector<float>, 2 * Pipeline::kLanes>& to) {
        float* partials[Pipeline::kLanes] { to[0].data(), to[2].data() };
        float* rest[Pipeline::kLanes] { to[1].data(), to[3].data() };
        if (! offline.rests)
            pipelines[(std::size_t) quality].process (mono.data(), partials, rest, n);
        else
            for (auto& t : to)
                std::fill_n (t.begin(), n, 0.0f);
        const std::int64_t at = position - pipelines[(std::size_t) quality].latency();
        for (std::size_t l = 0; l < (std::size_t) Pipeline::kLanes; ++l)
        {
            if (offline.heard != nullptr)
                for (int i = 0; i < n; ++i)
                    if (at + i >= 0)
                        (*offline.heard)[l].push_back (partials[l][i] + rest[l][i]);
            if (const auto* s = offline.sound[l]; s != nullptr)
                for (int i = 0; i < n; ++i)
                {
                    partials[l][i] = at + i >= 0 && at + i < (std::int64_t) s->size() ? (*s)[(std::size_t) (at + i)] : 0.0f;
                    rest[l][i] = 0.0f;
                }
        }
    };
    run (active, now);
    bool changed = false;
    if (coming >= 0)
    {
        run (coming, old);
        warm -= n;
        if (warm <= 0)
        {
            changed = true; // both have the same sound at different times; the change is made in one short fade
        }
    }

    // The original, as late as the conversion. While the quality changes it fades from one delay to the other in the same step.
    for (int c = 0; c < (stereo ? 2 : 1); ++c)
    {
        dryNext[(std::size_t) c].process (io[c], dryFade.data(), n);
        dry[(std::size_t) c].process (io[c], dryOut[c].data(), n);
        if (changed)
            for (int i = 0; i < n; ++i)
                dryOut[c][(std::size_t) i] += fadeGain (i) * (dryFade[(std::size_t) i] - dryOut[c][(std::size_t) i]);
    }

    const auto monitor = (Monitor) parameters.choice (Param::Monitor);
    laneLevel.setTarget (parameters.on (Param::LayerOn) && pipelines[(std::size_t) active].laneReady (1) ? dbToGain (parameters.get (Param::LayerLevel)) : 0.0);
    double left = 1.0, right = 1.0;
    equalPowerPan (parameters.get (Param::LayerPan) * 0.01, left, right);
    laneLeft.setTarget (left * kSqrt2);
    laneRight.setTarget (right * kSqrt2);
    later.setDelay ((int) std::lround (parameters.get (Param::LayerDelay) * 0.001 * fs));

    const auto pick = [monitor] (float p, float r) { return monitor == Monitor::Harmonics ? p : (monitor == Monitor::Noise ? r : p + r); };
    for (int i = 0; i < n; ++i)
    {
        const auto k = (std::size_t) i;
        float first = pick (now[0][k], now[1][k]), second = pick (now[2][k], now[3][k]);
        if (changed)
        {
            const float f = fadeGain (i);
            first += f * (pick (old[0][k], old[1][k]) - first);
            second += f * (pick (old[2][k], old[3][k]) - second);
        }
        wet[0][k] = first;
        work[k] = second;
    }
    later.process (work.data(), work.data(), n);
    for (int i = 0; i < n; ++i)
    {
        const auto k = (std::size_t) i;
        const auto g = (float) laneLevel.next();
        const float a = wet[0][k], b = work[k] * g;
        const auto l = (float) laneLeft.next(), r = (float) laneRight.next();
        wet[0][k] = stereo ? a + b * l : a + b;
        wet[1][k] = a + b * r;
    }
    if (changed)
        fadeAt += n;
    if (changed && fadeAt >= fadeLength)
    {
        condition[(std::size_t) active].store (Used);
        active = coming;
        coming = -1;
        const int l = pipelines[(std::size_t) active].latency();
        for (auto& d : dry)
            d.setDelay (l);
        shownLatency.store (l, std::memory_order_relaxed);
    }

    // Level match: the converted voice at the loudness of the original, by powers over three seconds of voice.
    const double forget = std::exp (-1.0 / (3.0 * fs));
    const bool level = parameters.on (Param::GainMatch);
    outputGain.setTarget (dbToGain (parameters.get (Param::OutputGain)));
    mix.setTarget (parameters.unit (Param::Mix));
    bypass.setTarget (parameters.on (Param::Bypass) ? 1.0 : 0.0);
    double outPower = 0.0;
    float outPeak = 0.0f;
    for (int i = 0; i < n; ++i)
    {
        const auto k = (std::size_t) i;
        {
            const double w = wet[0][k], d = gains[k] * (stereo ? 0.5 * ((double) dryOut[0][k] + dryOut[1][k]) : (double) dryOut[0][k]);
            if (d * d > 1.0e-7 || w * w > 1.0e-7) // pauses teach nothing
            {
                wetPower = w * w + forget * (wetPower - w * w);
                dryPower = d * d + forget * (dryPower - d * d);
            }
            if ((clock++ & 63) == 0)
                match.setTarget (level && wetPower > 1.0e-9 && dryPower > 1.0e-9 ? std::clamp (std::sqrt (dryPower / wetPower), 0.1, 10.0) : 1.0);
        }
        const auto g = (float) outputGain.next(), m = (float) mix.next(), e = (float) match.next();
        const double by = bypass.next();
        const auto b = (float) (by < 1.0e-6 ? 0.0 : (by > 1.0 - 1.0e-6 ? 1.0 : by));
        for (int c = 0; c < (stereo ? 2 : 1); ++c)
        {
            const float d = dryOut[c][k] * gains[k], w = wet[(std::size_t) c][k] * e;
            float y = d + m * (w - d);
            if (monitor == Monitor::Difference)
                y = w - d;
            else if (monitor == Monitor::Source)
                y = d;
            y *= g;
            y += b * (dryOut[c][k] - y);
            io[c][i] = y;
            outPower += 0.5 * (double) y * y * (stereo ? 1.0 : 2.0);
            outPeak = std::max (outPeak, std::abs (y));
        }
    }

    shown.time += n;
    position += n;
    const auto smooth = [n, this] (float old_, double power) {
        const double a = std::exp (-n / (0.1 * fs));
        return (float) powerToDb (a * dbToPower (old_) + (1.0 - a) * power / n);
    };
    shown.inputDb = smooth (shown.inputDb, inPower);
    shown.outputDb = smooth (shown.outputDb, outPower);
    const auto fall = (float) std::exp (-n / (0.4 * fs));
    shown.inputPeak = std::max (inPeak, shown.inputPeak * fall);
    shown.outputPeak = std::max (outPeak, shown.outputPeak * fall);
    shown.frame = pipelines[(std::size_t) active].state();
    shown.latency = pipelines[(std::size_t) active].latency();
    shown.quality = active % kNumQualities;
    shown.restoring = active >= kNumQualities;
    shown.voice = parameters.on (Param::ConvertOn) && shelves[TargetA].used != nullptr && pipelines[(std::size_t) active].ready();
}
} // namespace zygote::voice
