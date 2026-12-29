#include "DSP/Synthesis/DirectSynth.h"

#include <algorithm>
#include <cmath>
#include <complex>

namespace zygote::voice
{
namespace
{
float curveAt (const std::array<float, (std::size_t) kBands>& c, double hz) noexcept
{
    const double p = BandAxis::position (hz);
    const int b = std::min ((int) p, kBands - 2);
    return c[(std::size_t) b] + (float) (p - b) * (c[(std::size_t) b + 1] - c[(std::size_t) b]);
}
} // namespace

void Decomposer::frame (PartialFrame& now, PhasePath& path, const float* voice, float* rest, int n) noexcept
{
    if (n <= 0)
        return;
    const PartialFrame& before = tracker.previous();
    // The tracker keeps its own copy of the frame before; it is read before it is replaced.
    const auto old = before;
    path = tracker.advance (now);
    std::fill_n (rest, n, 0.0f);
    renderPartials (old, now, path, rest, n, 0.0, 1.0 / n, fs);
    for (int i = 0; i < n; ++i)
        rest[i] = voice[i] - rest[i];
}

void Breath::fill (const PhasePath& path, bool voiced, float* out, int n) noexcept
{
    constexpr float kDepth = 0.6f;
    const float even = 1.0f / std::sqrt (1.0f + 0.5f * kDepth * kDepth), size = 1.7320508f / 2147483648.0f;
    for (int i = 0; i < n; ++i)
    {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        out[i] = size * (float) (std::int32_t) state;
        if (voiced)
            out[i] *= even * (1.0f + kDepth * (float) std::cos (kTwoPi * std::fmod (path.at ((i + 1.0) / n), 1.0)));
    }
}

void DirectSynth::prepare (double sampleRate, bool quick)
{
    fs = sampleRate;
    shaper.prepare (sampleRate, quick);
    phases.prepare (sampleRate);
    throat.prepare (sampleRate);
    reset();
}

void DirectSynth::reset() noexcept
{
    now.silence();
    now.f0 = now.phase = now.slope = 0.0;
    last = now;
    locked = true;
}

float DirectSynth::newShare (float gain) noexcept
{
    const float x = std::clamp ((gain - 24.0f) / 12.0f, 0.0f, 1.0f);
    return x * x * (3.0f - 2.0f * x);
}

void DirectSynth::gainsFor (const Envelope& source, const Envelope& target, NoiseShaper::Gains& out) noexcept
{
    for (std::size_t b = 0; b < out.size(); ++b)
    {
        const float gain = target.noise[b] - source.noise[b], x = newShare (gain);
        out[b] = std::clamp (gain, -60.0f, 30.0f);
        if (x > 0.0f)
            out[b] = std::max (-90.0f, out[b] + 20.0f * std::log10 (std::max (1.0f - x, 1.0e-5f)));
    }
}

bool DirectSynth::newBreathFor (const Envelope& source, const Envelope& target, NoiseShaper::Gains& out) const noexcept
{
    const auto density = (float) (10.0 * std::log10 (0.5 * fs)); // white noise of power one has this much less in every hertz
    bool any = false;
    for (std::size_t b = 0; b < out.size(); ++b)
    {
        const float x = target.noise[b] > kFloorDb + 1.0f ? newShare (target.noise[b] - source.noise[b]) : 0.0f;
        out[b] = x > 0.0f ? target.noise[b] + density + 20.0f * std::log10 (x) : -200.0f;
        any = any || x > 0.0f;
    }
    return any;
}

void DirectSynth::build (const PartialFrame& source, const Envelope& sourceEnvelope, const TargetFrame& target) noexcept
{
    now.silence();
    now.seconds = source.seconds;
    now.f0 = now.slope = 0.0;
    if (source.f0 <= 0.0 || source.count < 1 || target.f0 <= 0.0)
        return;
    const double ratio = target.f0 / source.f0;
    now.f0 = target.f0;
    now.slope = target.slope;
    const bool same = std::abs (ratio - 1.0) < 1.0e-9;
    now.count = same ? source.count : std::min ({ (int) (std::min (0.49 * fs, 21000.0) / target.f0), (int) (source.count / ratio + 1.0e-6), kMaxPartials });
    const auto partial = [&] (int k) { return std::complex<double> (source.re[(std::size_t) k], source.im[(std::size_t) k]); };
    // The common slope of the phases says where in the cycle the pulse sits. Without it the phases are smooth over frequency and
    // can be read between two partials.
    std::complex<double> turn (0.0, 0.0);
    for (int k = 1; k < source.count; ++k)
        turn += partial (k + 1) * std::conj (partial (k));
    const double tau = std::arg (turn) / kTwoPi;
    std::array<float, (std::size_t) kBands> change;
    for (std::size_t b = 0; b < change.size(); ++b)
        change[b] = target.envelope.harmonic[b] - sourceEnvelope.harmonic[b];
    std::array<float, (std::size_t) kBands> renew;
    bool lost = false;
    for (std::size_t b = 0; b < renew.size(); ++b)
    {
        renew[b] = target.envelope.harmonic[b] > kFloorDb + 1.0f ? newShare (change[b]) : 0.0f;
        lost = lost || renew[b] > 0.0f;
    }
    if (lost)
    {
        // The step from what is there to what is not is no resonance, and neither is the slope that leads to it (four bands): seen by the
        // phases, the change goes on as it was before the edge. Otherwise the new highs would turn the lows, which nobody has asked to be touched.
        std::array<float, (std::size_t) kBands> edge {};
        for (int i = 0; i < kBands; ++i)
            for (int j = std::max (0, i - 4); j <= std::min (kBands - 1, i + 4); ++j)
                edge[(std::size_t) i] = std::max (edge[(std::size_t) i], renew[(std::size_t) j]);
        const auto first = (std::size_t) (std::find_if (edge.begin(), edge.end(), [] (float r) { return r < 0.01f; }) - edge.begin());
        if (first == edge.size())
            change.fill (0.0f);
        else
        {
            for (std::size_t i = first + 1; i < change.size(); ++i)
                change[i] += edge[i] * (change[i - 1] - change[i]);
            for (auto i = first; i-- > 0;) // a missing low end
                change[i] += edge[i] * (change[i + 1] - change[i]);
        }
        // The whole throat: what the recording has lost has no phase to start from.
        std::array<float, (std::size_t) kBands> shape;
        const float most = *std::max_element (target.envelope.harmonic.begin(), target.envelope.harmonic.end());
        for (std::size_t b = 0; b < shape.size(); ++b)
            shape[b] = target.envelope.harmonic[b] - most + 30.0f; // the clamp of PhaseOfGain is at 36 dB either way
        throat.set (shape);
    }
    phases.set (change);
    const auto join = [&] (int k) {
        const double hz = k * target.f0, x = curveAt (renew, hz);
        if (x <= 0.0)
            return;
        const auto fresh = std::polar (x * std::pow (10.0, 0.05 * curveAt (target.envelope.harmonic, hz)), kTwoPi * std::fmod (k * tau, 1.0) + throat.at (hz));
        const auto i = (std::size_t) k;
        now.re[i] = (float) ((1.0 - x) * now.re[i] + fresh.real());
        now.im[i] = (float) ((1.0 - x) * now.im[i] + fresh.imag());
    };
    for (int k = 1; k <= now.count; ++k)
    {
        if (same) // nothing is estimated that is known: the partial itself, through the difference of the envelopes
        {
            const double hz = k * source.f0;
            const double before = curveAt (sourceEnvelope.harmonic, hz);
            double gain = std::clamp (curveAt (target.envelope.harmonic, hz) - before, -90.0, 40.0);
            if (texture < 1.0f) // less of what departs from the smooth envelope
                gain += ((double) texture - 1.0) * std::clamp (20.0 * std::log10 (std::abs (partial (k)) + 1.0e-9) - before, -30.0, 24.0);
            const auto c = partial (k) * std::polar (std::pow (10.0, 0.05 * gain), phases.at (hz));
            now.re[(std::size_t) k] = (float) c.real();
            now.im[(std::size_t) k] = (float) c.imag();
            if (lost)
                join (k);
            continue;
        }
        const double at = k * ratio; // in partials of the source
        const int near = std::clamp ((int) std::lround (at), 1, source.count);
        const double level = curveAt (target.envelope.harmonic, k * target.f0);
        const double fine = std::clamp (20.0 * std::log10 (std::abs (partial (near)) + 1.0e-9) - curveAt (sourceEnvelope.harmonic, near * source.f0), -30.0, 24.0);
        const int low = std::clamp ((int) at, 1, std::max (source.count - 1, 1)), high = std::min (low + 1, source.count);
        const double x = std::clamp (at - low, 0.0, 1.0);
        const auto a = partial (low), b = partial (high);
        const auto ua = a / (std::abs (a) + 1.0e-12) * std::polar (1.0, -kTwoPi * low * tau), ub = b / (std::abs (b) + 1.0e-12) * std::polar (1.0, -kTwoPi * high * tau);
        const auto u = ((1.0 - x) * ua + x * ub) * std::polar (1.0, kTwoPi * std::fmod (k * tau, 1.0) + phases.at (k * target.f0));
        const double size = std::pow (10.0, 0.05 * (level + (double) texture * fine));
        const auto c = u / (std::abs (u) + 1.0e-12) * size;
        now.re[(std::size_t) k] = (float) c.real();
        now.im[(std::size_t) k] = (float) c.imag();
        if (lost)
            join (k);
    }
}

void DirectSynth::partials (const PartialFrame& before, const PartialFrame& source, const PhasePath& path, const Envelope& sourceEnvelope, const TargetFrame& target, float* out, int n) noexcept
{
    if (n <= 0)
        return;
    last = now;
    build (source, sourceEnvelope, target);
    const double ratio = source.f0 > 0.0 && target.f0 > 0.0 ? target.f0 / source.f0 : 1.0;
    if (before.f0 <= 0.0 && source.f0 <= 0.0)
        locked = true; // in silence nobody hears that the phase returns to the source's
    if (std::abs (ratio - 1.0) >= 1.0e-9)
        locked = false;
    PhasePath way;
    if (locked)
        way = path; // the very same way, corrections included
    else
    {
        // The phase runs on its own when the pitch is another one.
        way.start = last.phase;
        way.length = path.length;
        const bool from = last.f0 > 0.0, to = now.f0 > 0.0;
        way.f0 = from ? last.f0 : now.f0;
        way.f1 = to ? now.f0 : last.f0;
        way.d0 = from && to ? last.slope : 0.0;
        way.d1 = from && to ? now.slope : 0.0;
        way.fix = path.fix * ratio; // what the source turned out to do, the target does too
    }
    now.phase = way.at (1.0);
    renderPartials (last, now, way, out, n, 0.0, 1.0 / n, fs);
    now.phase = locked ? source.phase : now.phase - std::floor (now.phase);
}
} // namespace zygote::voice
