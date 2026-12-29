#include "DSP/Engine/SourceProfile.h"

#include <algorithm>
#include <cmath>

namespace zygote::voice
{
namespace
{
constexpr double kLowestPitch = 5.4918530963; // log2 (45)
const double kForget = std::exp (-kFrameSeconds / 25.0);

template <std::size_t N>
double quantile (const std::array<float, N>& h, double q) noexcept
{
    double total = 0.0;
    for (const float v : h)
        total += v;
    double sum = 0.0;
    const double want = q * total;
    for (std::size_t i = 0; i < N; ++i)
    {
        if (sum + h[i] >= want && h[i] > 0.0f)
            return (double) i + (want - sum) / h[i];
        sum += h[i];
    }
    return (double) N;
}
} // namespace

void SourceProfile::reset() noexcept
{
    levels.fill (0.0f);
    pitches.fill (0.0f);
    value = {};
    clear = clear2 = tilt = tilt2 = weight = voiced = 0.0;
    count = 0;
}

void SourceProfile::add (double f0, double loudness, const FrameStyle& style) noexcept
{
    if (loudness < -75.0)
        return; // silence teaches nothing
    const auto l = (std::size_t) std::clamp ((int) (loudness + 110.0), 0, kLevels - 1);
    for (auto& v : levels)
        v *= (float) kForget;
    levels[l] += 1.0f;
    const bool loud = loudness > value.top - 35.0 || voiced < 10.0;
    if (f0 > 0.0 && loud)
    {
        const double p = (std::log2 (f0) - kLowestPitch) * 24.0;
        for (auto& v : pitches)
            v *= (float) kForget;
        // Shared between two bins: the quantiles move without steps.
        const int i = std::clamp ((int) std::floor (p - 0.5), 0, kPitches - 2);
        const auto x = (float) std::clamp (p - 0.5 - i, 0.0, 1.0);
        pitches[(std::size_t) i] += 1.0f - x;
        pitches[(std::size_t) i + 1] += x;
        weight = weight * kForget + 1.0;
        const double a = 1.0 / weight;
        clear += a * (style.clear - clear);
        clear2 += a * ((double) style.clear * style.clear - clear2);
        tilt += a * (style.tilt - tilt);
        tilt2 += a * ((double) style.tilt * style.tilt - tilt2);
        voiced += 1.0;
    }
    if (++count % 8 != 0 && voiced > 30.0)
        return;
    value.top = quantile (levels, 0.95) - 110.0;
    if (voiced < 5.0)
        return;
    const auto pitchAt = [this] (double q) { return quantile (pitches, q) / 24.0 + kLowestPitch; };
    value.mu = pitchAt (0.5);
    value.sd = std::max (0.08, 0.5 * (pitchAt (0.84) - pitchAt (0.16)));
    value.clear = clear;
    value.tilt = tilt;
    value.clearSpread = std::max (1.0, std::sqrt (std::max (0.0, clear2 - clear * clear)));
    value.tiltSpread = std::max (1.0, std::sqrt (std::max (0.0, tilt2 - tilt * tilt)));
}

void MaterialObserver::reset (bool known, bool startsSinging) noexcept
{
    *this = {};
    if (known)
    {
        trust = 2.0;
        before = value = startsSinging ? 3.0 : -3.0;
        song = startsSinging;
        talk = ! startsSinging;
    }
}

bool knowSource (const Track& track, KnownSource& out)
{
    if (! normalOf ({ &track }, out.normal))
        return false;
    MaterialObserver m;
    int voiced = 0, said = 0;
    for (const float f : track.f0)
    {
        m.add (f);
        voiced += f > 0.0f ? 1 : 0;
        said += f > 0.0f && m.speaking() ? 1 : 0;
    }
    out.singing = 2 * said < voiced;
    return true;
}

void MaterialObserver::add (double f0) noexcept
{
    static const double follow = 1.0 - std::exp (-kFrameSeconds / 2.5);
    const bool voiced = f0 > 0.0;
    gap = voiced ? 0 : std::min (gap + 1, 1 << 20);
    if (gap <= 26) // a pause of more than 300 ms says nothing
    {
        active += follow * ((voiced ? 1.0 : 0.0) - active);
        activeWeight += follow * (1.0 - activeWeight);
    }
    if (! voiced)
    {
        run = 0;
        return;
    }
    past[(std::size_t) at] = std::log2 (f0) * 1200.0;
    at = at + 1 == kMemory ? 0 : at + 1;
    run = std::min (run + 1, 1 << 20);
    const auto ago = [this] (int k) { return past[(std::size_t) ((at - 1 - k + 2 * kMemory) % kMemory)]; };
    bool still = false;
    if (run >= kMemory)
    {
        double late = 0.0, early = 0.0;
        for (int k = 0; k < kMemory; ++k)
            (k < kMemory / 2 ? late : early) += ago (k) / (kMemory / 2);
        still = std::abs (late - early) < 60.0;
    }
    const double moved = run >= 6 ? std::abs (ago (0) - ago (5)) : 30.0; // in 58 ms
    const std::array<bool, (std::size_t) kFacts> facts { still, run >= 43, run >= 86, moved < 15.0, moved > 60.0 };
    weight += follow * (1.0 - weight);
    for (std::size_t i = 0; i < facts.size(); ++i)
        sums[i] += follow * ((facts[i] ? 1.0 : 0.0) - sums[i]);
    constexpr std::array<double, (std::size_t) kFacts> says { 5.465, 4.420, 4.818, 5.009, -5.288 };
    double raw = 8.432 * active / activeWeight - 7.509;
    for (std::size_t i = 0; i < says.size(); ++i)
        raw += says[i] * sums[i] / weight;
    seconds += kFrameSeconds;
    value = (before * trust + raw * seconds) / (trust + seconds); // little evidence, little to say
    song = value > (song ? -0.5 : 0.5);
    talk = value < (talk ? -0.7 : -1.5);
}
} // namespace zygote::voice
