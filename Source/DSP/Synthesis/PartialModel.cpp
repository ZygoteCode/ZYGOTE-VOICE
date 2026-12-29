#include "DSP/Synthesis/PartialModel.h"

#include "DSP/Core/MathUtils.h"

#include <algorithm>
#include <cmath>
#include <complex>

namespace zygote::voice
{
void renderPartials (const PartialFrame& a, const PartialFrame& b, const PhasePath& path, float* out, int samples, double firstU, double stepU, double sampleRate) noexcept
{
    const int partials = std::max (a.count, b.count);
    if (partials < 1)
        return;
    constexpr int kLanes = 32;
    const double top = 0.49 * sampleRate;
    for (int done = 0; done < samples; done += kLanes)
    {
        const int n = std::min (kLanes, samples - done);
        alignas (32) float c1[kLanes], s1[kLanes], ck[kLanes], sk[kLanes], u[kLanes], sum[kLanes] {};
        for (int i = 0; i < kLanes; ++i)
        {
            const double v = std::min (firstU + stepU * (done + std::min (i, n - 1)), 1.0);
            double p = path.at (v);
            p -= std::floor (p);
            c1[i] = ck[i] = (float) std::cos (kTwoPi * p);
            s1[i] = sk[i] = (float) std::sin (kTwoPi * p);
            u[i] = (float) v;
        }
        const double pitch = std::max (path.f0, path.f1);
        const int last = pitch > 0.0 ? std::min (partials, (int) (top / pitch)) : 0; // nothing folds back
        for (int k = 1; k <= last; ++k)
        {
            const auto i = (std::size_t) k;
            const float r0 = k <= a.count ? a.re[i] : 0.0f, i0 = k <= a.count ? a.im[i] : 0.0f;
            const float dr = (k <= b.count ? b.re[i] : 0.0f) - r0, di = (k <= b.count ? b.im[i] : 0.0f) - i0;
            for (int j = 0; j < kLanes; ++j)
            {
                sum[j] += (r0 + u[j] * dr) * ck[j] - (i0 + u[j] * di) * sk[j];
                const float c = ck[j] * c1[j] - sk[j] * s1[j];
                sk[j] = sk[j] * c1[j] + ck[j] * s1[j];
                ck[j] = c;
            }
        }
        for (int i = 0; i < n; ++i)
            out[done + i] += sum[i];
    }
}

PhasePath PhaseTracker::advance (PartialFrame& now) noexcept
{
    PhasePath path;
    path.start = last.phase;
    path.length = std::max (now.seconds - last.seconds, 1.0e-4);
    const bool from = last.f0 > 0.0, to = now.f0 > 0.0;
    // Into or out of silence the pitch stands still.
    path.f0 = from ? last.f0 : now.f0;
    path.d0 = from ? last.slope : 0.0;
    path.f1 = to ? now.f0 : last.f0;
    path.d1 = to ? now.slope : 0.0;
    if (from != to)
    {
        path.f0 = path.f1 = from ? last.f0 : now.f0;
        path.d0 = path.d1 = 0.0;
    }
    double phase = path.at (1.0);
    if (from && to && std::abs (std::log2 (now.f0 / last.f0)) < 0.25)
    {
        // How far do the partials turn against the predicted phase? The lowest ones say it without ambiguity, the higher ones
        // sharpen it. error: cycles of the fundamental.
        double error = 0.0;
        const int common = std::min (last.count, now.count);
        for (const int upTo : { 2, 5, 12, 30, 80 })
        {
            const int n = std::min (upTo, common);
            double num = 0.0, den = 1.0e-30;
            for (int k = 1; k <= n; ++k)
            {
                const auto i = (std::size_t) k;
                const std::complex<double> x (last.re[i], last.im[i]);
                const auto y = std::complex<double> (now.re[i], now.im[i]) * std::polar (1.0, -kTwoPi * std::fmod (k * (phase + error), 1.0));
                const auto r = y * std::conj (x);
                const double w = std::abs (r) / (1.0e-20 + std::sqrt (std::norm (x) + std::norm (y))); // strong in both
                num += w * k * std::arg (r) / kTwoPi;
                den += w * k * k;
            }
            const double step = num / den;
            error += std::clamp (step, -0.25 / n, 0.25 / n);
            if (n == common)
                break;
        }
        path.fix = std::clamp (error, -0.12, 0.12);
        phase += path.fix;
    }
    now.phase = phase;
    for (int k = 1; k <= now.count; ++k)
    {
        const auto i = (std::size_t) k;
        const auto y = std::complex<double> (now.re[i], now.im[i]) * std::polar (1.0, -kTwoPi * std::fmod (k * phase, 1.0));
        now.re[i] = (float) y.real();
        now.im[i] = (float) y.imag();
    }
    const double whole = std::floor (phase); // the numbers stay small in long phrases
    last = now;
    last.phase = now.phase = phase - whole;
    path.start -= whole;
    return path;
}
} // namespace zygote::voice
