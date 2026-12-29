#include "DSP/Representation/RepAnalyzer.h"

#include <algorithm>
#include <cmath>

namespace zygote::voice
{
namespace
{
double erbRate (double hz) noexcept { return 21.4 * std::log10 (1.0 + 0.00437 * hz); }
double erbRateInverse (double e) noexcept { return (std::pow (10.0, e / 21.4) - 1.0) / 0.00437; }
constexpr double kHighestPartial = 21000.0;
constexpr double kCalm = 75.0; // the noise is averaged over at least 150 Hz: a single bin would jump by 6 dB from frame to frame
constexpr int kPeriods[] = { 4, 6, 8, 10, 12, 16, 18, 20, 24 }; // even, and sizes the transform can do

double toDb (double power) noexcept { return 10.0 * std::log10 (std::max (power, 1.0e-16)); }
} // namespace

BandAxis::BandAxis() noexcept
{
    const double lo = erbRate (kLowestBand), hi = erbRate (kHighestBand);
    for (int b = 0; b < kBands; ++b)
        centre[(std::size_t) b] = erbRateInverse (lo + (hi - lo) * b / (kBands - 1));
    edge[0] = 0.0;
    for (int b = 1; b < kBands; ++b)
        edge[(std::size_t) b] = std::sqrt (centre[(std::size_t) b - 1] * centre[(std::size_t) b]);
    edge[(std::size_t) kBands] = 22050.0;
}

double BandAxis::position (double hz) noexcept
{
    static const double lo = erbRate (kLowestBand), hi = erbRate (kHighestBand);
    return std::clamp ((erbRate (std::max (hz, 0.0)) - lo) / (hi - lo) * (kBands - 1), 0.0, (double) (kBands - 1));
}

const BandAxis& bandAxis() noexcept
{
    static const BandAxis axis;
    return axis;
}

int RepAnalyzer::periodsFor (double f0) noexcept
{
    const double wanted = std::max (4.0, 0.020 * f0); // at least 20 ms, for a calm estimate of the noise
    for (const int p : kPeriods)
        if (p >= wanted - 1.0e-9)
            return p;
    return kPeriods[std::size (kPeriods) - 1];
}

int RepAnalyzer::shortPeriodsFor (double f0) noexcept
{
    const double wanted = 0.012 * f0;
    for (const int p : { 2, 4, 6, 8, 10, 12, 16 })
        if (p >= wanted - 1.0e-9)
            return p;
    return 16;
}

int RepAnalyzer::samplesPerPeriod (double f0) const noexcept
{
    int n = 32;
    while (n < 1.1 * std::min (fs, 50000.0) / f0)
        n *= 2;
    return n;
}

int RepAnalyzer::reach (double f0) const noexcept
{
    if (f0 <= 0.0)
        return plainSize / 2 + taps;
    // A falling pitch makes one side longer; analyse() limits how far it may fall.
    return (int) std::ceil (halfFrame (std::clamp (f0, kLowestF0, kHighestF0)) * fs * 1.4) + taps + 1;
}

int RepAnalyzer::shortReach (double f0) const noexcept
{
    return std::max ((int) std::ceil (halfFrame (std::clamp (f0, kLowestF0, kHighestF0)) * fs), plainSize / 2) + taps / 2 + 2;
}

void RepAnalyzer::prepare (double sampleRate)
{
    fs = sampleRate;
    taps = 16 * std::max (1, (int) std::ceil (fs / 50000.0));
    plainSize = 1024;
    while (plainSize < 0.75 * 1024.0 * fs / 46000.0)
        plainSize *= 2;
    ffts.clear();
    int largest = 0;
    const auto need = [&] (int n) {
        if (std::any_of (ffts.begin(), ffts.end(), [n] (const auto& f) { return f->size() == n; }))
            return;
        ffts.push_back (std::make_unique<RealFft>());
        ffts.back()->prepare (n);
        largest = std::max (largest, n);
    };
    need (plainSize);
    for (double f = kLowestF0; f <= kHighestF0 * 1.001; f *= 1.0005) // every pair of period count and period length that occurs
    {
        const double g = std::min (f, kHighestF0);
        need (periodsFor (g) * samplesPerPeriod (g));
        need (shortPeriodsFor (g) * samplesPerPeriod (g));
    }
    warped.assign ((std::size_t) largest, 0.0f);
    segment.assign ((std::size_t) largest, 0.0f);
    for (auto* v : { &re, &im, &power })
        v->assign ((std::size_t) largest / 2 + 1, 0.0f);
    window.assign ((std::size_t) plainSize, 0.0f);
    for (int i = 0; i < plainSize; ++i)
        window[(std::size_t) i] = (float) (0.5 - 0.5 * std::cos (kTwoPi * i / plainSize));
    cumulative.assign ((std::size_t) largest / 2 + 2, 0.0);
    partialDb.assign ((std::size_t) (kHighestPartial / kLowestF0) + 4, 0.0);
    noiseDb.assign (partialDb.size() + 1, 0.0);

    // Band-limited interpolation: 16 points at the common rates, Kaiser window.
    sinc.assign ((std::size_t) ((kPhases + 1) * taps), 0.0f);
    const auto bessel = [] (double x) {
        double s = 1.0, t = 1.0;
        for (int k = 1; k < 24; ++k)
        {
            t *= (x / (2.0 * k)) * (x / (2.0 * k));
            s += t;
        }
        return s;
    };
    const double cut = 16.0 / taps;
    std::vector<double> row ((std::size_t) taps);
    for (int p = 0; p <= kPhases; ++p)
    {
        double sum = 0.0;
        for (int k = 0; k < taps; ++k)
        {
            const double d = k - (taps / 2 - 1) - (double) p / kPhases, r = d / (taps / 2);
            const double w = std::abs (r) < 1.0 ? bessel (6.5 * std::sqrt (1.0 - r * r)) / bessel (6.5) : 0.0;
            row[(std::size_t) k] = (std::abs (d) < 1.0e-12 ? 1.0 : std::sin (kPi * cut * d) / (kPi * cut * d)) * w;
            sum += row[(std::size_t) k];
        }
        for (int k = 0; k < taps; ++k)
            sinc[(std::size_t) (p * taps + k)] = (float) (row[(std::size_t) k] / sum);
    }
}

RealFft& RepAnalyzer::transform (int size) noexcept
{
    for (auto& f : ffts)
        if (f->size() == size)
            return *f;
    return *ffts.front(); // cannot happen: prepare() has made all of them
}

void RepAnalyzer::plain (const float* centre, std::array<float, (std::size_t) kBands>& out) noexcept
{
    const auto& axis = bandAxis();
    double sum2 = 0.0;
    for (int i = 0; i < plainSize; ++i)
    {
        const double w = window[(std::size_t) i];
        segment[(std::size_t) i] = centre[i - plainSize / 2] * (float) w;
        sum2 += w * w;
    }
    transform (plainSize).forward (segment.data(), re.data(), im.data());
    const double scale = 2.0 / (fs * sum2), step = fs / plainSize;
    const int bins = plainSize / 2 + 1;
    cumulative[0] = 0.0;
    for (int k = 0; k < bins; ++k)
        cumulative[(std::size_t) k + 1] = cumulative[(std::size_t) k] + ((double) re[(std::size_t) k] * re[(std::size_t) k] + (double) im[(std::size_t) k] * im[(std::size_t) k]) * scale * step;
    // The power up to a frequency: entry k + 1 ends half a bin above bin k.
    const auto upTo = [&] (double hz) {
        const double x = std::clamp (hz / step + 0.5, 0.0, (double) bins);
        const int k = std::min ((int) x, bins - 1);
        return cumulative[(std::size_t) k] + (x - k) * (cumulative[(std::size_t) k + 1] - cumulative[(std::size_t) k]);
    };
    for (int b = 0; b < kBands; ++b)
    {
        const double hz = axis.centre[(std::size_t) b];
        const double from = std::max (std::min (axis.edge[(std::size_t) b], hz - kCalm), 0.0), to = std::min (std::max (axis.edge[(std::size_t) b + 1], hz + kCalm), 0.5 * fs);
        out[(std::size_t) b] = std::max ((float) toDb ((upTo (to) - upTo (from)) / (to - from)), kFloorDb - 40.0f);
    }
}

void RepAnalyzer::analyse (const float* centre, double f0, double slope, double curve, Envelope& out, PartialFrame* partials, int available) noexcept
{
    if (partials != nullptr)
    {
        partials->silence();
        partials->f0 = 0.0;
        partials->slope = 0.0;
    }
    if (! (f0 > 0.0))
    {
        out.harmonic.fill (kFloorDb);
        plain (centre, out.noise);
        return;
    }
    const auto& axis = bandAxis();
    const double f = std::clamp (f0, kLowestF0, kHighestF0);
    const int periods = periodsFor (f), per = samplesPerPeriod (f), n = periods * per;
    // The pitch in the frame is f 2^(s t + q t^2 / 2), to second order f (1 + a t + b t^2 / 2): the phase in cycles is
    // f (t + a t^2 / 2 + b t^3 / 6). Its inverse, by Newton steps from the centre outwards, gives the reading positions.
    constexpr double ln2 = 0.693147180559945309;
    const double half = 0.5 * periods / f;
    // Within these limits the pitch never falls below 0.38 of its value in the frame, so the phase always runs forwards and the
    // reading positions stay within 1.36 half frames.
    double a = std::clamp (ln2 * slope, -0.25 / half, 0.25 / half);
    double b = std::clamp (a * a + ln2 * curve, -0.3 / (half * half), 0.3 / (half * half));
    if (available > 0)
    {
        const double room = (available - taps / 2 - 1) / fs;
        const auto farthest = [half] (double p, double q) {
            double t = half;
            for (int i = 0; i < 4; ++i)
                t -= (t * (1.0 + t * (0.5 * p + q * t * (1.0 / 6.0))) - half) / (1.0 + t * (p + 0.5 * q * t));
            return t;
        };
        for (int i = 0; i < 6 && farthest (a, b) > room; ++i)
        {
            a *= i < 5 ? 0.6 : 0.0;
            b *= i < 5 ? 0.6 : 0.0;
        }
    }
    double sum = 0.0, sum2 = 0.0;
    const double turn = kTwoPi / n;
    for (const int side : { 1, -1 })
    {
        double t = 0.0;
        for (int i = side > 0 ? n / 2 : n / 2 - 1; i >= 0 && i < n; i += side)
        {
            const double x = ((double) i / per - 0.5 * periods) / f; // seconds at a constant pitch
            t += side / (per * f) / (1.0 + t * (a + 0.5 * b * t));
            if (i == n / 2)
                t = 0.0;
            for (int k = 0; k < 2; ++k)
                t -= (t * (1.0 + t * (0.5 * a + b * t * (1.0 / 6.0))) - x) / (1.0 + t * (a + 0.5 * b * t));
            const double rate = 1.0 + t * (a + 0.5 * b * t);
            const double w = 0.5 - 0.5 * std::cos (turn * i);
            const double pos = t * fs, whole = std::floor (pos), u = (pos - whole) * kPhases;
            const int p = std::min ((int) u, kPhases - 1);
            const float g = (float) (u - p);
            const float* row = sinc.data() + p * taps;
            const float* s = centre + (std::ptrdiff_t) whole - (taps / 2 - 1);
            float v0 = 0.0f, v1 = 0.0f;
            for (int k = 0; k < taps; ++k)
            {
                v0 += row[k] * s[k];
                v1 += row[k + taps] * s[k];
            }
            warped[(std::size_t) i] = v0 + g * (v1 - v0);
            segment[(std::size_t) i] = warped[(std::size_t) i] * (float) (w / std::sqrt (rate));
            sum += w;
            sum2 += w * w;
        }
    }
    auto& fft = transform (n);
    fft.forward (segment.data(), re.data(), im.data());
    const int bins = n / 2 + 1;
    for (int k = 0; k < bins; ++k)
        power[(std::size_t) k] = re[(std::size_t) k] * re[(std::size_t) k] + im[(std::size_t) k] * im[(std::size_t) k];

    const int count = std::min ((int) (std::min (0.5 * fs - 0.5 * f, kHighestPartial) / f), (int) partialDb.size() - 1);
    if (count < 1)
    {
        out.harmonic.fill (kFloorDb);
        plain (centre, out.noise);
        return;
    }
    const auto noiseAfter = [&] (int k) { // mean of the clean bins between partial k and k + 1
        double s = 0.0;
        for (int d = 2; d <= periods - 2; ++d)
            s += power[(std::size_t) std::min (periods * k + d, bins - 1)];
        return s / (periods - 3);
    };
    const double perHertz = 2.0 / (sum2 * per * f), perSine = 4.0 / (sum * sum);
    double left = noiseAfter (0);
    noiseDb[0] = toDb (left * perHertz);
    for (int k = 1; k <= count; ++k)
    {
        const double right = noiseAfter (k), here = power[(std::size_t) std::min (periods * k, bins - 1)];
        // A partial below the noise has no level that could be measured: it is set 6 dB under the noise that falls on its bin.
        const double under = 0.5 * (left + right);
        partialDb[(std::size_t) k] = toDb (std::max (here - under, 0.25 * under) * perSine);
        noiseDb[(std::size_t) k] = toDb (right * perHertz);
        left = right;
    }

    int next = 1; // first partial that is not below the band at hand
    for (int band = 0; band < kBands; ++band)
    {
        const auto bi = (std::size_t) band;
        const double hz = axis.centre[bi], lo = axis.edge[bi], hi = axis.edge[bi + 1];
        double s = 0.0;
        int inside = 0;
        while (next <= count && next * f < lo)
            ++next;
        for (int k = next; k <= count && k * f < hi; ++k, ++inside)
            s += std::pow (10.0, 0.1 * partialDb[(std::size_t) k]);
        double h;
        if (inside >= 2)
            h = toDb (s / inside);
        else
        {
            const double x = std::clamp (hz / f, 1.0, (double) count);
            const int k = std::min ((int) x, std::max (count - 1, 1));
            const double u = count > 1 ? x - k : 0.0;
            h = partialDb[(std::size_t) k] + u * (partialDb[(std::size_t) std::min (k + 1, count)] - partialDb[(std::size_t) k]);
        }
        out.harmonic[bi] = std::max ((float) h, kFloorDb);
        // The noise of the gaps inside the band, widened to 150 Hz; where fewer than two are inside, a line between neighbours.
        const double from = std::min (lo, hz - kCalm), to = std::max (hi, hz + kCalm);
        const int g0 = std::max ((int) std::ceil (from / f - 0.5), 0), g1 = std::min ((int) std::floor (to / f - 0.5), count);
        double level;
        if (g1 > g0)
        {
            double p = 0.0;
            for (int g = g0; g <= g1; ++g)
                p += std::pow (10.0, 0.1 * noiseDb[(std::size_t) g]);
            level = toDb (p / (g1 - g0 + 1));
        }
        else
        {
            const double y = std::clamp (hz / f - 0.5, 0.0, (double) count);
            const int k = std::min ((int) y, count - 1);
            level = noiseDb[(std::size_t) k] + (y - k) * (noiseDb[(std::size_t) k + 1] - noiseDb[(std::size_t) k]);
        }
        out.noise[bi] = std::max ((float) level, kFloorDb - 40.0f);
    }

    if (partials == nullptr)
        return;
    const int few = shortPeriodsFor (f), m = few * per, first = (n - m) / 2;
    double area = 0.0;
    for (int i = 0; i < m; ++i)
    {
        const double w = 0.5 - 0.5 * std::cos (kTwoPi * i / m);
        segment[(std::size_t) i] = warped[(std::size_t) (first + i)] * (float) w;
        area += w;
    }
    transform (m).forward (segment.data(), re.data(), im.data());
    // The window begins few / 2 whole cycles before the centre: the phases refer to the centre.
    const float scale = (float) (2.0 / area);
    partials->f0 = f;
    partials->slope = a * f;
    partials->count = std::min (count, kMaxPartials);
    for (int k = 1; k <= partials->count; ++k)
    {
        const auto bin = (std::size_t) std::min (few * k, m / 2), i = (std::size_t) k;
        partials->re[i] = re[bin] * scale;
        partials->im[i] = im[bin] * scale;
    }
}

float loudnessOf (const Envelope& e, double f0) noexcept
{
    // K weighting: high shelf of 4 dB above 1.5 kHz and a high-pass near 38 Hz, as magnitudes on the band axis.
    static const auto weight = [] {
        std::array<double, (std::size_t) kBands> w {};
        for (int b = 0; b < kBands; ++b)
        {
            const double f = bandAxis().centre[(std::size_t) b], r = f / 1500.0, h = f / 38.0;
            w[(std::size_t) b] = (1.0 + 2.5119 * r * r * r * r) / (1.0 + r * r * r * r) * (h * h * h * h) / (1.0 + h * h * h * h);
        }
        return w;
    }();
    const auto& axis = bandAxis();
    double sum = 0.0;
    for (int b = 0; b < kBands; ++b)
    {
        const auto i = (std::size_t) b;
        const double width = axis.edge[i + 1] - axis.edge[i];
        double p = std::pow (10.0, 0.1 * e.noise[i]) * width;
        if (f0 > 0.0)
            p += 0.5 * std::pow (10.0, 0.1 * e.harmonic[i]) * width / f0;
        sum += p * weight[i];
    }
    return (float) toDb (sum);
}
} // namespace zygote::voice
