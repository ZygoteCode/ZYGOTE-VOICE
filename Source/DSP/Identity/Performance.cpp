#include "DSP/Identity/Performance.h"

#include <algorithm>
#include <cmath>

namespace zygote::voice
{
namespace
{
struct Ranges
{
    std::array<bool, (std::size_t) kBands> low {}, high {}, middle {};
    int lows = 0, highs = 0, middles = 0;
    Ranges() noexcept
    {
        for (std::size_t b = 0; b < low.size(); ++b)
        {
            const double f = bandAxis().centre[b];
            lows += (low[b] = f > 300.0 && f < 1200.0) ? 1 : 0;
            highs += (high[b] = f > 2500.0 && f < 6000.0) ? 1 : 0;
            middles += (middle[b] = f > 500.0 && f < 4000.0) ? 1 : 0;
        }
    }
};
const Ranges& ranges() noexcept
{
    static const Ranges r;
    return r;
}

/** Linear interpolation between order statistics, as numpy.quantile does. */
double quantile (std::vector<double>& v, double q)
{
    std::sort (v.begin(), v.end());
    const double x = q * (double) (v.size() - 1);
    const auto i = (std::size_t) x;
    return i + 1 < v.size() ? v[i] + (x - (double) i) * (v[i + 1] - v[i]) : v.back();
}
} // namespace

FrameStyle styleOf (const Envelope& e, double f0) noexcept
{
    const auto& r = ranges();
    double low = 0.0, high = 0.0, clear = 0.0;
    for (std::size_t b = 0; b < e.harmonic.size(); ++b)
    {
        if (r.low[b])
            low += e.harmonic[b];
        if (r.high[b])
            high += e.harmonic[b];
        if (r.middle[b])
            clear += e.harmonic[b] - e.noise[b];
    }
    return { (float) (clear / r.middles - 10.0 * std::log10 (std::max (f0, 1.0))), (float) (low / r.lows - high / r.highs) };
}

bool normalOf (const std::vector<const Track*>& tracks, VoiceNormal& out)
{
    std::vector<double> loud;
    for (const auto* t : tracks)
        loud.insert (loud.end(), t->loudness.begin(), t->loudness.end());
    if (loud.size() < 20)
        return false;
    VoiceNormal n;
    n.top = quantile (loud, 0.95);
    std::vector<double> pitch, clear, tilt;
    for (const double gate : { n.top - 35.0, -1.0e9 })
    {
        pitch.clear();
        clear.clear();
        tilt.clear();
        for (const auto* t : tracks)
            for (int i = 0; i < t->frames(); ++i)
            {
                const auto k = (std::size_t) i;
                if (t->f0[k] <= 0.0f || t->loudness[k] <= gate)
                    continue;
                const auto s = styleOf (t->envelope[k], t->f0[k]);
                pitch.push_back (std::log2 ((double) t->f0[k]));
                clear.push_back (s.clear);
                tilt.push_back (s.tilt);
            }
        if (pitch.size() >= 20)
            break;
    }
    if (pitch.size() < 20)
        return false;
    const auto meanAndSpread = [] (const std::vector<double>& v, double& mean, double& spread) {
        double s = 0.0, q = 0.0;
        for (const double x : v)
            s += x;
        mean = s / (double) v.size();
        for (const double x : v)
            q += (x - mean) * (x - mean);
        spread = std::max (1.0, std::sqrt (q / (double) v.size()));
    };
    meanAndSpread (clear, n.clear, n.clearSpread);
    meanAndSpread (tilt, n.tilt, n.tiltSpread);
    n.mu = quantile (pitch, 0.5);
    n.sd = std::max (0.08, 0.5 * (quantile (pitch, 0.84) - quantile (pitch, 0.16)));
    out = n;
    return true;
}

void PerformanceReader::read (double f0, double slope, double voicing, double loudness, const FrameStyle& style, const VoiceNormal& n, double sounding, std::array<float, (std::size_t) kPerformance>& p) noexcept
{
    static const double follow = 1.0 - std::exp (-kFrameSeconds / 0.08);
    const bool voiced = f0 > 0.0;
    if (voiced)
    {
        clear = started ? clear + follow * (style.clear - clear) : style.clear;
        tilt = started ? tilt + follow * (style.tilt - tilt) : style.tilt;
        started = true;
    }
    p.fill (0.0f);
    if (voiced)
    {
        p[0] = 1.0f;
        p[1] = (float) std::clamp ((std::log2 (f0) - n.mu) / n.sd, -3.5, 3.5);
        p[2] = (float) std::log2 (std::max (sounding, 1.0) / 200.0);
        p[4] = (float) std::clamp (slope / 3.0, -2.0, 2.0);
    }
    p[3] = (float) std::clamp ((loudness - n.top) / 12.0, -6.0, 1.5);
    // Before the first voiced frame there is no style: the training data say 0 there, less the normal value.
    p[5] = 0.5f * (float) std::clamp (((started ? clear : 0.0) - n.clear) / n.clearSpread, -3.0, 3.0);
    p[6] = 0.5f * (float) std::clamp (((started ? tilt : 0.0) - n.tilt) / n.tiltSpread, -3.0, 3.0);
    p[7] = (float) voicing;
}

Audibility audibilityOf (double loudness, double top, bool voiced) noexcept
{
    const auto a = (float) (1.0 / (1.0 + std::exp (-(loudness - top + 42.0) / 4.0)));
    return { voiced ? a : 0.0f, a };
}

void relative (const Envelope& e, float loudness, std::array<float, (std::size_t) kEnvelope>& out) noexcept
{
    for (std::size_t b = 0; b < e.harmonic.size(); ++b)
    {
        out[b] = std::max (e.harmonic[b] - loudness, kFloor);
        out[b + (std::size_t) kBands] = std::max (e.noise[b] - loudness, kNoiseFloor);
    }
}
} // namespace zygote::voice
