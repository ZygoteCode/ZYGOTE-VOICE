#include "DSP/Representation/PlainSpectrum.h"

#include <algorithm>
#include <cmath>

namespace zygote::voice
{
namespace
{
constexpr double kCalm = 75.0;    // a band reaches at least so many hertz to both sides
constexpr int kApart = 44;        // so many bands are narrower than the distance of two partials can be: there they are counted one by one
constexpr int kCounted = 48;
constexpr double kLobe = 37.1490; // width of the main lobe of the window, 0.61 x 44100 / 1024 x sqrt 2

struct Edges
{
    std::array<float, (std::size_t) kBands> low {}, high {};
    Edges() noexcept
    {
        const auto& a = bandAxis();
        for (std::size_t b = 0; b < low.size(); ++b)
        {
            low[b] = (float) std::max (0.0, std::min (a.edge[b], a.centre[b] - kCalm));
            high[b] = (float) std::min (22050.0, std::max (b + 1 < low.size() ? a.edge[b + 1] : 22050.0, a.centre[b] + kCalm));
        }
    }
};
} // namespace

void plainOf (const Envelope& e, double f0, std::array<float, (std::size_t) kBands>& out) noexcept
{
    static const Edges edges;
    constexpr float kLn = 0.230258509f;
    std::array<float, (std::size_t) kBands> power;
    for (std::size_t b = 0; b < power.size(); ++b)
        power[b] = std::exp (kLn * e.noise[b]);
    if (f0 > 0.0)
    {
        const double f = std::max (f0, 40.0);
        std::array<float, (std::size_t) kCounted> level;
        const auto& centre = bandAxis().centre;
        for (int k = 0, i = 1; k < kCounted; ++k)
        {
            const double at = (k + 1) * f;
            while (i < kBands - 1 && centre[(std::size_t) i] < at)
                ++i;
            const auto j = (std::size_t) i;
            const auto x = (float) std::clamp ((at - centre[j - 1]) / (centre[j] - centre[j - 1]), 0.0, 1.0);
            level[(std::size_t) k] = 0.5f * std::exp (kLn * (e.harmonic[j - 1] + x * (e.harmonic[j] - e.harmonic[j - 1])));
        }
        for (std::size_t b = 0; b < power.size(); ++b)
        {
            const double lo = edges.low[b], hi = edges.high[b];
            if (b < (std::size_t) kApart && kCounted * f > hi) // all partials of the band are among those counted
            {
                double sum = 0.0;
                const int first = std::max (1, (int) std::ceil ((lo - 4.0 * kLobe) / f)), last = std::min (kCounted, (int) ((hi + 4.0 * kLobe) / f));
                for (int k = first; k <= last; ++k)
                    sum += level[(std::size_t) k - 1] * 0.5 * (std::erf ((hi - k * f) / kLobe) - std::erf ((lo - k * f) / kLobe));
                power[b] += (float) (sum / (hi - lo));
            }
            else
                power[b] += (float) (0.5 * std::exp (kLn * e.harmonic[b]) / f);
        }
    }
    for (std::size_t b = 0; b < power.size(); ++b)
        out[b] = 4.342944819f * std::log (power[b] + 1.0e-20f);
}
} // namespace zygote::voice
