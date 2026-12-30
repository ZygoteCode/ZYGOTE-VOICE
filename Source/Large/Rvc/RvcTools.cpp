#include "Large/Rvc/RvcTools.h"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <numeric>

namespace zygote::large
{
namespace
{
constexpr double kTurn = 2.0 * std::numbers::pi;
// scipy.signal.butter (N=5, Wn=48, btype="high", fs=16000) and lfilter_zi of it.
constexpr std::array<double, 6> kB { 0.9699606451838447, -4.849803225919223, 9.699606451838447, -9.699606451838447, 4.849803225919223, -0.9699606451838447 };
constexpr std::array<double, 6> kA { 1.0, -4.939001819168364, 9.757863526739543, -9.639544849413458, 4.761506797356209, -0.9408236532054606 };
constexpr std::array<double, 5> kStart { -0.9699605304939276, 3.8798421289715876, -5.819763203738301, 3.879842142541546, -0.9699605372808581 };

double filtered (double x, std::array<double, 5>& z) noexcept
{
    const double y = kB[0] * x + z[0];
    for (std::size_t k = 0; k < 4; ++k)
        z[k] = kB[k + 1] * x + z[k + 1] - kA[k + 1] * y;
    z[4] = kB[5] * x - kA[5] * y;
    return y;
}
} // namespace

void withoutRumble (std::vector<float>& x)
{
    constexpr std::size_t kEdge = 18;
    if (x.size() <= kEdge)
        return;
    const std::size_t n = x.size();
    std::vector<double> y;
    y.reserve (n + 2 * kEdge);
    for (std::size_t i = kEdge; i > 0; --i)
        y.push_back (2.0 * x[0] - x[i]);
    y.insert (y.end(), x.begin(), x.end());
    for (std::size_t i = 1; i <= kEdge; ++i)
        y.push_back (2.0 * x[n - 1] - x[n - 1 - i]);
    for (int way = 0; way < 2; ++way)
    {
        auto z = kStart;
        for (auto& v : z)
            v *= y.front();
        for (auto& v : y)
            v = filtered (v, z);
        std::reverse (y.begin(), y.end());
    }
    for (std::size_t i = 0; i < n; ++i)
        x[i] = (float) y[i + kEdge];
}

float RumbleFilter::next (float x) noexcept { return (float) filtered (x, z); }

// ---- formants ---------------------------------------------------------------------------------------------

FormantShift::FormantShift()
{
    fft.prepare (kSize);
    for (int i = 0; i < kSize; ++i)
        window.push_back (0.5 - 0.5 * std::cos (kTurn * i / kSize));
    piece.resize ((std::size_t) kSize);
    for (auto* v : { &re, &im, &magnitude, &phaseless, &none })
        v->assign ((std::size_t) fft.numBins(), 0.0f);
}

void FormantShift::frame (const float* x, double quefrency, double timbre, double* sum, double* weight)
{
    constexpr int kBins = kSize / 2 + 1;
    const int cut = std::min ((int) (quefrency * 1.0e-3 * 16000.0), kSize / 2);
    for (std::size_t i = 0; i < piece.size(); ++i)
        piece[i] = (float) (window[i] * x[i]);
    fft.forward (piece.data(), re.data(), im.data());
    // The envelope: what of the logarithm of the spectrum moves slowly from line to line.
    for (std::size_t k = 0; k < (std::size_t) kBins; ++k)
        phaseless[k] = (float) std::log (std::max (std::hypot ((double) re[k], (double) im[k]), 1.0e-12));
    std::fill (none.begin(), none.end(), 0.0f);
    std::vector<float> slow ((std::size_t) kSize);
    fft.inverse (phaseless.data(), none.data(), slow.data());
    for (int i = 1; i < cut; ++i)
        slow[(std::size_t) i] *= 2.0f;
    std::fill (slow.begin() + std::min (cut + 1, kSize), slow.end(), 0.0f);
    fft.forward (slow.data(), magnitude.data(), none.data());
    for (std::size_t k = 0; k < (std::size_t) kBins; ++k)
    {
        const double at = (double) k / timbre;
        double warped = 0.0;
        if (at <= kBins - 1)
        {
            const auto i = (std::size_t) at;
            const double u = at - (double) i, a = std::exp ((double) magnitude[i]), b = std::exp ((double) magnitude[std::min (i + 1, (std::size_t) kBins - 1)]);
            warped = a + u * (b - a);
        }
        const auto g = (float) (warped / std::max (std::exp ((double) magnitude[k]), 1.0e-12));
        re[k] *= g;
        im[k] *= g;
    }
    fft.inverse (re.data(), im.data(), slow.data());
    for (std::size_t i = 0; i < slow.size(); ++i)
    {
        sum[i] += window[i] * slow[i];
        weight[i] += window[i] * window[i];
    }
}

void FormantShift::whole (std::vector<float>& x, double quefrency, double timbre)
{
    if (isNeutral (quefrency, timbre) || x.empty())
        return;
    // Windows from 768 samples before the beginning on, every 256, as far as there is sound: the same places as Applio's stream has them, whose delay of one window is taken away again.
    constexpr int kBefore = kSize - kHop;
    std::vector<float> y ((std::size_t) kBefore, 0.0f);
    y.insert (y.end(), x.begin(), x.end());
    y.resize (y.size() + (std::size_t) (2 * kSize), 0.0f);
    std::vector<double> sum (y.size(), 0.0), weight (y.size(), 0.0);
    for (std::size_t at = 0; at + (std::size_t) kSize <= y.size(); at += (std::size_t) kHop)
        frame (y.data() + at, quefrency, timbre, sum.data() + at, weight.data() + at);
    for (std::size_t i = 0; i < x.size(); ++i)
        x[i] = (float) (sum[i + (std::size_t) kBefore] / std::max (weight[i + (std::size_t) kBefore], 1.0e-12));
}

void FormantShift::end (const std::vector<float>& x, int wanted, double quefrency, double timbre, std::vector<float>& out)
{
    const auto n = (std::ptrdiff_t) x.size();
    wanted = (int) std::min<std::ptrdiff_t> (wanted, n);
    out.assign (x.end() - wanted, x.end());
    if (isNeutral (quefrency, timbre) || n < kSize)
        return;
    const int all = (int) std::min<std::ptrdiff_t> (n, wanted + kSize);
    std::vector<double> sum ((std::size_t) all, 0.0), weight ((std::size_t) all, 0.0);
    for (int at = all - kSize; at >= 0; at -= kHop)
        frame (x.data() + (n - all) + at, quefrency, timbre, sum.data() + at, weight.data() + at);
    for (int i = 0; i < wanted; ++i)
    {
        const auto k = (std::size_t) (all - wanted + i);
        out[(std::size_t) i] = (float) (sum[k] / std::max (weight[k], 0.02)); // the very last moments, which only the end of one window has seen, fade: nobody hears them yet
    }
}

// ---- loudness ---------------------------------------------------------------------------------------------

namespace
{
/** Root of the mean square of windows of a second (two halves), every half second, centred; silence before and after. */
std::vector<double> loudnessOf (const std::vector<float>& x, double rate)
{
    const auto hop = (std::ptrdiff_t) rate / 2, size = 2 * hop, n = (std::ptrdiff_t) x.size();
    std::vector<double> out;
    for (std::ptrdiff_t t = 0; t <= n / std::max<std::ptrdiff_t> (1, hop); ++t)
    {
        double sum = 0.0;
        for (auto i = std::max<std::ptrdiff_t> (0, t * hop - hop); i < std::min (n, t * hop + hop); ++i)
            sum += (double) x[(std::size_t) i] * x[(std::size_t) i];
        out.push_back (std::sqrt (sum / (double) size));
    }
    return out;
}
double between (const std::vector<double>& v, double at)
{
    at = std::clamp (at, 0.0, (double) (v.size() - 1));
    const auto i = (std::size_t) at;
    return v[i] + (at - (double) i) * (v[std::min (i + 1, v.size() - 1)] - v[i]);
}
} // namespace

void withLoudnessOf (const std::vector<float>& original, double originalRate, std::vector<float>& made, double madeRate, double keep)
{
    if (keep >= 1.0 || original.empty() || made.empty())
        return;
    const auto a = loudnessOf (original, originalRate), b = loudnessOf (made, madeRate);
    // RVC stretches these lines over the whole sound, so that they come up to a quarter of a second too late at its beginning and as much too early at its end; here every one of them lies where it was measured.
    for (std::size_t i = 0; i < made.size(); ++i)
    {
        const double at = 2.0 * (double) i / madeRate, own = between (a, at), other = std::max (between (b, at), 1.0e-6);
        made[i] = (float) (made[i] * std::pow (own, 1.0 - keep) * std::pow (other, keep - 1.0));
    }
}

void LoudnessFollower::process (double power, float* made, int n, double keep)
{
    double sum = 0.0;
    for (int i = 0; i < n; ++i)
        sum += (double) made[i] * made[i];
    own[(std::size_t) at] = power;
    other[(std::size_t) at] = sum / std::max (1, n);
    at = (at + 1) % kSteps;
    double goal = 1.0;
    if (keep < 1.0)
    {
        const double a = std::accumulate (own.begin(), own.end(), 0.0) / kSteps, b = std::accumulate (other.begin(), other.end(), 0.0) / kSteps;
        goal = std::clamp (std::pow (std::sqrt (a) / std::max (std::sqrt (b), 1.0e-6), 1.0 - keep), 0.0, 8.0);
    }
    const double from = gain;
    for (int i = 0; i < n; ++i)
        made[i] = (float) (made[i] * (from + (goal - from) * (i + 1.0) / n));
    gain = goal;
}

// ---- pitch ------------------------------------------------------------------------------------------------

double nearestNote (double hz) noexcept
{
    static constexpr std::array<double, 54> notes { 49.00, 51.91, 55.00, 58.27, 61.74, 65.41, 69.30, 73.42, 77.78, 82.41, 87.31, 92.50, 98.00, 103.83, 110.00, 116.54, 123.47, 130.81,
                                                    138.59, 146.83, 155.56, 164.81, 174.61, 185.00, 196.00, 207.65, 220.00, 233.08, 246.94, 261.63, 277.18, 293.66, 311.13, 329.63, 349.23, 369.99,
                                                    392.00, 415.30, 440.00, 466.16, 493.88, 523.25, 554.37, 587.33, 622.25, 659.25, 698.46, 739.99, 783.99, 830.61, 880.00, 932.33, 987.77, 1046.50 };
    return *std::min_element (notes.begin(), notes.end(), [hz] (double a, double b) { return std::abs (a - hz) < std::abs (b - hz); });
}

void autotune (std::vector<double>& hz, double strength)
{
    for (auto& f : hz)
        if (f > 0.0)
            f += (nearestNote (f) - f) * strength;
}

int proposedKey (const std::vector<double>& hz, double wanted)
{
    // The median of the pitch with straight lines through the silences.
    std::vector<std::size_t> there;
    for (std::size_t i = 0; i < hz.size(); ++i)
        if (hz[i] > 0.0)
            there.push_back (i);
    if (there.size() < 2 || ! (wanted > 0.0))
        return 0;
    std::vector<double> all (hz.size());
    for (std::size_t i = 0, k = 0; i < hz.size(); ++i)
    {
        while (k + 1 < there.size() && there[k + 1] <= i)
            ++k;
        if (i <= there.front())
            all[i] = hz[there.front()];
        else if (k + 1 >= there.size())
            all[i] = hz[there.back()];
        else
            all[i] = hz[there[k]] + (hz[there[k + 1]] - hz[there[k]]) * (double) (i - there[k]) / (double) (there[k + 1] - there[k]);
    }
    std::sort (all.begin(), all.end());
    const double middle = 0.5 * (all[(all.size() - 1) / 2] + all[all.size() / 2]);
    return middle > 0.0 ? std::clamp ((int) std::nearbyint (12.0 * std::log2 (wanted / middle)), -12, 12) : 0;
}

float stepOf (double hz) noexcept
{
    const auto mel = [] (double f) { return 1127.0 * std::log (1.0 + f / 700.0); };
    static const double low = mel (50.0), high = mel (1100.0);
    return hz > 0.0 ? (float) std::nearbyint (std::clamp ((mel (hz) - low) * 254.0 / (high - low) + 1.0, 1.0, 255.0)) : 1.0f;
}

// ---- source -----------------------------------------------------------------------------------------------

void RvcSource::prepare (Kind k, int r, int h)
{
    kind = k;
    rate = r;
    hop = h;
}

void RvcSource::make (const double* hz, int count, double before, double after, const float* grain, double& phase, std::vector<float>& out) const
{
    const auto n = (std::size_t) count * (std::size_t) hop;
    const auto rows_ = (std::size_t) rows();
    out.resize (rows_ * n);
    const auto noise = [] (bool sings) { return sings ? 0.003f : 0.1f / 3.0f; };
    double p = phase;
    for (int t = 0; t < count; ++t)
        for (int i = 0; i < hop; ++i)
        {
            const auto k = (std::size_t) t * (std::size_t) hop + (std::size_t) i;
            double f = hz[t];
            if (kind == Kind::Gliding) // from the middle of one hundredth of a second to the middle of the next
            {
                const double u = (i + 0.5) / hop - 0.5, other = u < 0.0 ? (t > 0 ? hz[t - 1] : before) : (t + 1 < count ? hz[t + 1] : after);
                f += std::abs (u) * (other - f);
            }
            const bool sings = f > 0.0;
            p += f / rate;
            if (! sings)
            {
                for (std::size_t r = 0; r < rows_; ++r)
                    out[r * n + k] = noise (false) * grain[r * n + k];
                continue;
            }
            const double c = std::cos (kTurn * p), s = std::sin (kTurn * p);
            double re = 1.0, im = 0.0; // e^(i r phase), one turn further for every overtone
            for (std::size_t r = 0; r < rows_; ++r)
            {
                const double x = re * c - im * s;
                im = re * s + im * c;
                re = x;
                // The overtones of MRF begin anywhere: a phase of their own, always the same.
                const double start = r == 0 ? 0.0 : kTurn * std::fmod (0.618033988749895 * (double) r, 1.0);
                out[r * n + k] = (float) (0.1 * (r == 0 ? im : im * std::cos (start) + re * std::sin (start))) + noise (true) * grain[r * n + k];
            }
        }
    phase = p - std::floor (p);
}

double Dice::uniform() noexcept
{
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return (double) (std::int64_t) state * 1.0842021724855044e-19;
}

void Dice::fill (float* x, std::size_t n, float scale) noexcept
{
    for (std::size_t i = 0; i < n; i += 2)
    {
        double a, b, r;
        do
        {
            a = uniform();
            b = uniform();
            r = a * a + b * b;
        } while (r >= 1.0 || r < 1.0e-30);
        const double g = std::sqrt (-2.0 * std::log (r) / r) * scale;
        x[i] = (float) (g * a);
        if (i + 1 < n)
            x[i + 1] = (float) (g * b);
    }
}
} // namespace zygote::large
