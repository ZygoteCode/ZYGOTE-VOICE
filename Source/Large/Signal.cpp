#include "Large/Signal.h"

#include "DSP/Core/Fft.h"
#include "DSP/Core/Kernels.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <future>
#include <limits>
#include <numeric>

namespace zygote::large
{
namespace
{
constexpr double kTurn = 6.283185307179586;
constexpr int kFilterSteps = 512; // of the tables of the resamplers

double bessel (double x)
{
    double sum = 1.0, term = 1.0;
    for (int k = 1; k < 40 && term > 1.0e-12 * sum; ++k)
    {
        term *= (0.5 * x / k) * (0.5 * x / k);
        sum += term;
    }
    return sum;
}

/** Reflects a position into 0 .. n - 1, the ends themselves not doubled. */
std::ptrdiff_t mirrored (std::ptrdiff_t i, std::ptrdiff_t n)
{
    if (n == 1)
        return 0;
    const std::ptrdiff_t period = 2 * (n - 1);
    i = ((i % period) + period) % period;
    return i < n ? i : period - i;
}

/** From where to where the filters of a bank are not zero: all the rest need not be added up. */
std::vector<std::pair<int, int>> spansOf (const std::vector<float>& bank, int bands, int bins)
{
    std::vector<std::pair<int, int>> spans ((std::size_t) bands);
    for (int b = 0; b < bands; ++b)
    {
        const float* w = bank.data() + (std::ptrdiff_t) b * bins;
        int from = 0, to = bins;
        while (from < bins && w[from] == 0.0f)
            ++from;
        while (to > from && w[to - 1] == 0.0f)
            --to;
        spans[(std::size_t) b] = { from, to };
    }
    return spans;
}

/** Magnitudes (or, power, their squares) of windows of `size` samples, the first one centred at `first`, `hop` apart, through a bank of filters. */
MelRows rowsOf (const std::vector<float>& x, int size, int hop, int first, int frames, const std::vector<float>& bank, int bands, double floorPower, bool power = false, double least = 1.0e-5)
{
    MelRows out;
    out.bands = bands;
    out.frames = frames;
    out.rows.assign ((std::size_t) frames * (std::size_t) bands, 0.0f);
    voice::RealFft fft;
    fft.prepare (size);
    const int bins = fft.numBins();
    const auto spans = spansOf (bank, bands, bins);
    std::vector<float> window ((std::size_t) size), piece ((std::size_t) size), re ((std::size_t) bins), im ((std::size_t) bins);
    for (int i = 0; i < size; ++i)
        window[(std::size_t) i] = (float) (0.5 - 0.5 * std::cos (kTurn * i / size));
    const auto n = (std::ptrdiff_t) x.size();
    for (int t = 0; t < frames && n > 0; ++t)
    {
        const std::ptrdiff_t from = first + (std::ptrdiff_t) t * hop - size / 2;
        for (int i = 0; i < size; ++i)
        {
            const std::ptrdiff_t at = from + i;
            piece[(std::size_t) i] = window[(std::size_t) i] * x[(std::size_t) (at >= 0 && at < n ? at : mirrored (at, n))];
        }
        fft.forward (piece.data(), re.data(), im.data());
        for (std::size_t k = 0; k < re.size(); ++k)
        {
            const double e = (double) re[k] * re[k] + (double) im[k] * im[k] + floorPower;
            re[k] = (float) (power ? e : std::sqrt (e));
        }
        for (int b = 0; b < bands; ++b)
        {
            const float* w = bank.data() + (std::ptrdiff_t) b * bins;
            double sum = 0.0;
            for (int k = spans[(std::size_t) b].first; k < spans[(std::size_t) b].second; ++k)
                sum += (double) w[k] * re[(std::size_t) k];
            out.rows[(std::size_t) t * (std::size_t) bands + (std::size_t) b] = (float) std::log (std::max (sum, least));
        }
    }
    return out;
}

/** Triangles of area one over equal steps of a mel scale. */
template <typename There, typename Back>
std::vector<float> bankOf (double rate, int size, int bands, double low, double high, There&& there, Back&& back)
{
    std::vector<double> c ((std::size_t) bands + 2);
    const double a = there (low), b = there (high);
    for (std::size_t i = 0; i < c.size(); ++i)
        c[i] = back (a + (b - a) * (double) i / (double) (bands + 1));
    const int bins = size / 2 + 1;
    std::vector<float> w ((std::size_t) bands * (std::size_t) bins);
    for (int m = 0; m < bands; ++m)
        for (int k = 0; k < bins; ++k)
        {
            const auto i = (std::size_t) m;
            const double f = k * rate / size, up = (f - c[i]) / (c[i + 1] - c[i]), down = (c[i + 2] - f) / (c[i + 2] - c[i + 1]);
            w[i * (std::size_t) bins + (std::size_t) k] = (float) (std::max (0.0, std::min (up, down)) * 2.0 / (c[i + 2] - c[i]));
        }
    return w;
}
} // namespace

namespace
{
/** cut: the middle of the slope, in shares of the lower half rate; crossings of the sine on each side; beta of the window after Kaiser. table: of this filter. */
std::vector<float> resampled (const std::vector<float>& x, double from, double to, double cut, int crossings, const std::vector<float>& table)
{
    if (x.empty() || std::abs (from - to) < 1.0e-9)
        return x;
    cut *= std::min (1.0, to / from);
    const double reach = crossings / cut; // in samples of x
    std::vector<float> y ((std::size_t) std::ceil ((double) x.size() * to / from));
    const auto n = (std::ptrdiff_t) x.size();
    for (std::size_t i = 0; i < y.size(); ++i)
    {
        const double at = (double) i * from / to;
        const auto a = std::max<std::ptrdiff_t> (0, (std::ptrdiff_t) std::ceil (at - reach)), b = std::min<std::ptrdiff_t> (n - 1, (std::ptrdiff_t) std::floor (at + reach));
        double sum = 0.0;
        for (std::ptrdiff_t k = a; k <= b; ++k)
        {
            const double p = std::abs ((double) k - at) * cut * kFilterSteps;
            const auto j = (std::size_t) p;
            const auto u = (float) (p - (double) j);
            sum += x[(std::size_t) k] * (table[j] + u * (table[j + 1] - table[j]));
        }
        y[i] = (float) (cut * sum);
    }
    return y;
}

std::vector<float> filterOf (int crossings, double beta)
{
    std::vector<float> t ((std::size_t) (crossings * kFilterSteps + 2), 0.0f);
    for (int i = 0; i <= crossings * kFilterSteps; ++i)
    {
        const double v = (double) i / kFilterSteps, u = v / crossings;
        t[(std::size_t) i] = (float) ((i == 0 ? 1.0 : std::sin (0.5 * kTurn * v) / (0.5 * kTurn * v)) * bessel (beta * std::sqrt (std::max (0.0, 1.0 - u * u))) / bessel (beta));
    }
    return t;
}
} // namespace

std::vector<float> resample (const std::vector<float>& x, double from, double to, bool sharp)
{
    static const std::vector<float> usual = filterOf (48, 9.0), fine = filterOf (192, 9.0);
    return resampled (x, from, to, sharp ? 0.985 : 0.97, sharp ? 192 : 48, sharp ? fine : usual);
}

namespace
{
/** The same as resampled() where the two rates are whole numbers: then the filter stands in few places between two samples, and is worked out once for each of them. Fifteen times as fast. */
std::vector<float> resampledInPlaces (const std::vector<float>& x, double from, double to, double cut, int crossings, const std::vector<float>& table)
{
    const auto a = (std::int64_t) std::llround (from), b = (std::int64_t) std::llround (to), g = std::gcd (a, b), up = b / g, down = a / g;
    if (x.empty() || std::abs (from - (double) a) > 1.0e-9 || std::abs (to - (double) b) > 1.0e-9 || a == b || up > 4096)
        return resampled (x, from, to, cut, crossings, table);
    cut *= std::min (1.0, to / from);
    const auto half = (std::ptrdiff_t) std::ceil (crossings / cut) + 1, wide = 2 * half + 1;
    std::vector<float> filters ((std::size_t) (up * wide), 0.0f);
    for (std::int64_t p = 0; p < up; ++p)
    {
        const double at = (double) (p * down % up) / (double) up; // between the sample before and the next one
        for (std::ptrdiff_t k = -half; k <= half; ++k)
            if (const double d = std::abs ((double) k - at) * cut; d < crossings)
            {
                const double s = d * kFilterSteps;
                const auto j = (std::size_t) s;
                filters[(std::size_t) (p * wide + k + half)] = (float) (cut * (table[j] + (s - (double) j) * (table[j + 1] - table[j])));
            }
    }
    std::vector<float> padded (x.size() + 2 * (std::size_t) half + 1, 0.0f);
    std::copy (x.begin(), x.end(), padded.begin() + half);
    std::vector<float> y ((std::size_t) std::ceil ((double) x.size() * to / from));
    const auto& kernels = voice::kernels();
    for (std::size_t i = 0; i < y.size(); ++i)
    {
        const auto n = (std::int64_t) i;
        y[i] = kernels.dot (filters.data() + (n % up) * wide, padded.data() + n * down / up, (int) wide);
    }
    return y;
}
} // namespace

std::vector<float> resampleAsSoxr (const std::vector<float>& x, double from, double to)
{
    static const std::vector<float> table = filterOf (124, 18.3);
    return resampledInPlaces (x, from, to, 0.9557, 124, table);
}

std::vector<float> resampleQuickly (const std::vector<float>& x, double from, double to)
{
    static const std::vector<float> table = filterOf (48, 9.0);
    return resampledInPlaces (x, from, to, 0.97, 48, table);
}

namespace
{
// Slaney's scale: even steps up to 1 kHz, then logarithmic.
double slaney (double f) { return f < 1000.0 ? f / (200.0 / 3.0) : 15.0 + std::log (f / 1000.0) / (std::log (6.4) / 27.0); }
double slaneyBack (double m) { return m < 15.0 ? m * 200.0 / 3.0 : 1000.0 * std::exp (std::log (6.4) / 27.0 * (m - 15.0)); }
} // namespace

double workingRate (double rate) noexcept { return rate >= 32000.0 ? rate : std::fmod (44100.0, rate) == 0.0 ? 44100.0 : 48000.0; }

namespace
{
const std::vector<float>& bankForSound()
{
    static const auto bank = bankOf (44100.0, 2048, 128, 0.0, 22050.0, slaney, slaneyBack);
    return bank;
}
} // namespace

MelRows melForSound (const std::vector<float>& x)
{
    const auto& bank = bankForSound();
    return rowsOf (x, 2048, 512, 256, (int) (x.size() / 512), bank, 128, 1.0e-9);
}

const std::array<double, 128>& middlesForSound()
{
    static const auto middles = [] {
        const auto& bank = bankForSound();
        std::array<double, 128> out {};
        const std::size_t bins = bank.size() / out.size();
        for (std::size_t b = 0; b < out.size(); ++b)
        {
            double sum = 0.0, area = 0.0;
            for (std::size_t k = 0; k < bins; ++k)
            {
                sum += (double) bank[b * bins + k] * (double) k * 44100.0 / 2048.0;
                area += bank[b * bins + k];
            }
            out[b] = sum / std::max (area, 1.0e-12);
        }
        return out;
    }();
    return middles;
}

MelRows melForPitch (const std::vector<float>& x)
{
    static const auto bank = bankOf (16000.0, 1024, 128, 30.0, 8000.0, [] (double f) { return 2595.0 * std::log10 (1.0 + f / 700.0); }, [] (double m) { return 700.0 * (std::pow (10.0, m / 2595.0) - 1.0); });
    return rowsOf (x, 1024, 160, 0, 1 + (int) (x.size() / 160), bank, 128, 0.0);
}

MelRows melForFcpe (const std::vector<float>& x)
{
    static const auto bank = bankOf (16000.0, 1024, 128, 0.0, 8000.0, slaney, slaneyBack);
    auto out = rowsOf (x, 1024, 160, 80, std::max (1, (int) (x.size() / 160)), bank, 128, 1.0e-9);
    out.rows.insert (out.rows.end(), out.rows.end() - 128, out.rows.end());
    ++out.frames;
    return out;
}

namespace
{
constexpr std::size_t kHalfMinute = 480000;

/** The logarithms of the bands that Whisper hears, of these frames of half a minute. */
MelRows bandsForWords (const std::vector<float>& piece, int first, int frames, int bands)
{
    static const auto small = bankOf (16000.0, 400, 80, 0.0, 8000.0, slaney, slaneyBack), large = bankOf (16000.0, 400, 128, 0.0, 8000.0, slaney, slaneyBack);
    auto out = rowsOf (piece, 400, 160, first * 160, frames, bands == 128 ? large : small, bands == 128 ? 128 : 80, 0.0, true, 1.0e-10);
    for (auto& v : out.rows)
        v /= 2.302585092994046f;
    return out;
}

/** Whisper holds them against the loudest moment of the half minute. */
void heldAgainstLoudest (MelRows& m)
{
    const float top = *std::max_element (m.rows.begin(), m.rows.end());
    for (auto& v : m.rows)
        v = 0.25f * (std::max (v, top - 8.0f) + 4.0f);
}
} // namespace

MelRows melForWords (const std::vector<float>& x, std::size_t from, int bands)
{
    std::vector<float> piece (kHalfMinute, 0.0f);
    if (from < x.size())
        std::copy_n (x.begin() + (std::ptrdiff_t) from, std::min (kHalfMinute, x.size() - from), piece.begin());
    auto out = bandsForWords (piece, 0, 3000, bands);
    heldAgainstLoudest (out);
    return out;
}

MelRows bandsUpTo (const std::vector<float>& x, int frames, float& loudest)
{
    // rowsOf() mirrors a sound at its edges; here there is silence round it.
    constexpr int kPad = 200;
    std::vector<float> y (x.size() + 2 * kPad, 0.0f);
    std::copy (x.begin(), x.end(), y.begin() + kPad);
    static const auto bank = bankOf (16000.0, 400, 80, 0.0, 8000.0, slaney, slaneyBack);
    const auto last = (std::int64_t) (x.size() / 160); // the frame at the end
    const int there = (int) std::min<std::int64_t> (frames, last + 1);
    auto m = rowsOf (y, 400, 160, (int) (last + 1 - there) * 160 + kPad, there, bank, 80, 0.0, true, 1.0e-10);
    for (auto& v : m.rows)
        v /= 2.302585092994046f;
    loudest = m.rows.empty() ? -10.0f : *std::max_element (m.rows.begin(), m.rows.end());
    if (there < frames) // before the beginning there is nothing, not even silence: bandsHeld() leaves these rows
        m.rows.insert (m.rows.begin(), (std::size_t) (frames - there) * 80, std::numeric_limits<float>::infinity());
    m.frames = frames;
    return m;
}

void bandsHeld (MelRows& m, float loudest)
{
    for (auto& v : m.rows)
        v = std::isinf (v) ? 0.0f : 0.25f * (std::max (v, loudest - 8.0f) + 4.0f);
}

MelRows WordsAgain::next (const std::vector<float>& x, std::int64_t start)
{
    constexpr int kFrames = 3000, kBands = 80;
    const auto have = start + (std::int64_t) std::min (x.size(), kHalfMinute), at = start / 160; // number of the first frame
    std::vector<float> piece (kHalfMinute, 0.0f);
    std::copy_n (x.begin(), std::min (kHalfMinute, x.size()), piece.begin());
    MelRows out;
    out.frames = kFrames;
    out.bands = kBands;
    out.rows.assign ((std::size_t) (kFrames * kBands), (float) std::log (1.0e-10) / 2.302585092994046f); // where there is nothing yet
    const auto work = [&] (int from, int to) {
        if (from >= to)
            return;
        const auto rows = bandsForWords (piece, from, to - from, kBands).rows;
        std::copy (rows.begin(), rows.end(), out.rows.begin() + (std::ptrdiff_t) from * kBands);
    };
    // The first two frames look over the edge, and so do those that were the last ones; whatever lies between has been worked out before.
    const int last = (int) std::min<std::int64_t> (kFrames, (have + 200 - start) / 160 + 1);
    const int from = (int) std::clamp<std::int64_t> (known - at, 2, last), kept = known > at && (std::int64_t) rowsBefore.size() / kBands > at - first ? from : 2;
    work (0, std::min (2, last));
    if (kept > 2)
        std::copy_n (rowsBefore.begin() + (std::ptrdiff_t) ((at + 2 - first) * kBands), (std::ptrdiff_t) (kept - 2) * kBands, out.rows.begin() + 2 * kBands);
    work (kept, last);
    rowsBefore = out.rows;
    first = at;
    known = std::min<std::int64_t> ((have - 200) / 160 + 1, at + kFrames - 2); // up to here nothing looks beyond the end
    heldAgainstLoudest (out);
    return out;
}

MelRows bankForWho (const std::vector<float>& x)
{
    constexpr int kSize = 400, kStep = 160, kPadded = 512, kBands = 80;
    MelRows out;
    out.bands = kBands;
    out.frames = x.size() < kSize ? 0 : 1 + (int) ((x.size() - kSize) / kStep);
    out.rows.assign ((std::size_t) out.frames * kBands, 0.0f);
    const auto mel = [] (double f) { return 1127.0 * std::log (1.0 + f / 700.0); };
    const double low = mel (20.0), delta = (mel (8000.0) - low) / (kBands + 1);
    static const std::vector<float> window = [] {
        std::vector<float> w (kSize);
        for (int i = 0; i < kSize; ++i)
            w[(std::size_t) i] = (float) std::pow (0.5 - 0.5 * std::cos (kTurn * i / (kSize - 1)), 0.85);
        return w;
    }();
    voice::RealFft fft;
    fft.prepare (kPadded);
    std::vector<float> piece (kPadded), re ((std::size_t) fft.numBins()), im (re.size());
    for (int t = 0; t < out.frames; ++t)
    {
        const float* from = x.data() + (std::ptrdiff_t) t * kStep;
        const double mean = std::accumulate (from, from + kSize, 0.0) / kSize;
        for (int i = 0; i < kSize; ++i) // without the constant part, and the highs raised
            piece[(std::size_t) i] = window[(std::size_t) i] * (float) ((from[i] - mean) - 0.97 * (from[std::max (0, i - 1)] - mean));
        std::fill (piece.begin() + kSize, piece.end(), 0.0f);
        fft.forward (piece.data(), re.data(), im.data());
        for (int b = 0; b < kBands; ++b)
        {
            const double left = low + b * delta;
            double sum = 0.0;
            for (int k = 0; k < kPadded / 2; ++k)
                if (const double p = (mel (k * 16000.0 / kPadded) - left) / delta; p > 0.0 && p < 2.0)
                    sum += std::min (p, 2.0 - p) * ((double) re[(std::size_t) k] * re[(std::size_t) k] + (double) im[(std::size_t) k] * im[(std::size_t) k]);
            out.rows[(std::size_t) t * kBands + (std::size_t) b] = (float) std::log (std::max (sum, 1.1920928955078125e-7));
        }
    }
    return out;
}
namespace
{
constexpr int kMouthBands = 40, kShapes = 16, kLooks = 3, kLook = 320, kLookFft = 512;

/** Linear between two values of the sorted numbers, as in the laboratory. */
double quantileOf (std::vector<float> v, double q)
{
    if (v.empty())
        return 0.0;
    std::sort (v.begin(), v.end());
    const double at = q * (double) (v.size() - 1);
    const auto i = (std::size_t) at;
    return v[i] + (at - (double) i) * (v[std::min (i + 1, v.size() - 1)] - v[i]);
}

/** One region of the spectrum with edges 200 Hz wide, nothing delayed: blocks that lap over by more than the filter rings. */
std::vector<float> regionOf (const std::vector<float>& x, double low, double high, std::ptrdiff_t needed = 0)
{
    constexpr int kSize = 65536, kLap = 8192;
    voice::RealFft fft;
    fft.prepare (kSize);
    std::vector<float> piece ((std::size_t) kSize), re ((std::size_t) fft.numBins()), im (re.size()), y (x.size(), 0.0f);
    const auto edge = [] (double v) { return std::clamp (v / 200.0 + 0.5, 0.0, 1.0); };
    for (std::ptrdiff_t from = -kLap; from + kLap < (std::ptrdiff_t) x.size(); from += kSize - 2 * kLap)
    {
        if (from + kSize - kLap <= needed) // nobody asks for what is before that
            continue;
        for (int i = 0; i < kSize; ++i)
            piece[(std::size_t) i] = from + i >= 0 && from + i < (std::ptrdiff_t) x.size() ? x[(std::size_t) (from + i)] : 0.0f;
        fft.forward (piece.data(), re.data(), im.data());
        for (std::size_t k = 0; k < re.size(); ++k)
        {
            const double f = (double) k * 16000.0 / kSize;
            const auto w = (float) (edge (f - low) * edge (high - f));
            re[k] *= w;
            im[k] *= w;
        }
        fft.inverse (re.data(), im.data(), piece.data());
        for (int i = kLap; i < kSize - kLap; ++i)
            if (from + i >= 0 && from + i < (std::ptrdiff_t) x.size())
                y[(std::size_t) (from + i)] = piece[(std::size_t) i];
    }
    return y;
}
} // namespace

std::vector<float> mouthOf (const std::vector<float>& x, int rows, int wanted)
{
    std::vector<float> out ((std::size_t) std::max (0, rows) * (std::size_t) kMouth, 0.0f);
    const auto n = (std::ptrdiff_t) x.size();
    if (rows <= 0 || n < 400)
        return out;
    const auto sampleAt = [&x, n] (std::ptrdiff_t i) { return i >= 0 && i < n ? x[(std::size_t) i] : 0.0f; };

    // ---- the shape of the spectrum ----
    static const std::vector<float> bank = [] {
        const auto mel = [] (double f) { return 2595.0 * std::log10 (1.0 + f / 700.0); };
        std::array<double, (std::size_t) kMouthBands + 2> c {};
        for (std::size_t i = 0; i < c.size(); ++i)
            c[i] = 700.0 * (std::pow (10.0, (mel (60.0) + (mel (8000.0) - mel (60.0)) * (double) i / (kMouthBands + 1)) / 2595.0) - 1.0);
        const int bins = kLookFft / 2 + 1;
        std::vector<float> w ((std::size_t) (kMouthBands * bins));
        for (int b = 0; b < kMouthBands; ++b)
        {
            double sum = 0.0;
            const auto i = (std::size_t) b;
            const auto of = [&] (int k) { const double f = k * 16000.0 / kLookFft; return std::max (0.0, std::min ((f - c[i]) / (c[i + 1] - c[i]), (c[i + 2] - f) / (c[i + 2] - c[i + 1]))); };
            for (int k = 0; k < bins; ++k)
                sum += of (k);
            for (int k = 0; k < bins; ++k)
                w[i * (std::size_t) bins + (std::size_t) k] = (float) (of (k) / sum);
        }
        return w;
    }();
    static constexpr std::array<double, (std::size_t) kShapes> larger { 0.9, 1.7, 2.7, 3.3, 4.5, 5.3, 6.2, 6.2, 7.0, 7.0, 7.7, 7.7, 7.7, 8.3, 9.0, 9.0 };
    const auto looks = (std::size_t) rows * kLooks, bands = (std::size_t) kMouthBands;
    static const auto spans = spansOf (bank, kMouthBands, kLookFft / 2 + 1);
    static const auto bell = [] {
        std::array<float, (std::size_t) kLook> w {};
        for (int k = 0; k < kLook; ++k)
            w[(std::size_t) k] = (float) (0.5 - 0.5 * std::cos (kTurn * k / kLook));
        return w;
    }();
    const auto first = wanted > 0 ? (std::size_t) std::max (0, rows - wanted) : 0;
    std::vector<float> all (looks), power (looks * bands);
    // The regions of the spectrum, for the breath, are cut out beside it; and so is every second half of the looks.
    constexpr int kLong = 400;
    const auto needed = (std::ptrdiff_t) ((double) first / rows * (double) n) - kLong;
    std::array<std::vector<float>, 3> region;
    auto lowest = std::async (std::launch::async, [&] { region[0] = regionOf (x, 250.0, 1500.0); });
    auto others = std::async (std::launch::async, [&] {
        region[1] = regionOf (x, 1500.0, 3500.0, needed);
        region[2] = regionOf (x, 3500.0, 7000.0, needed);
    });
    const auto look = [&] (std::size_t from, std::size_t to) {
        voice::RealFft fft;
        fft.prepare (kLookFft);
        const auto bins = (std::size_t) fft.numBins();
        std::vector<float> piece ((std::size_t) kLookFft, 0.0f), re (bins), im (bins);
        for (auto i = from; i < to; ++i)
        {
            const auto at = (std::ptrdiff_t) std::nearbyint (((double) i + 0.5) / (double) looks * (double) n);
            for (int k = 0; k < kLook; ++k)
                piece[(std::size_t) k] = sampleAt (at - kLook / 2 + k) * bell[(std::size_t) k];
            fft.forward (piece.data(), re.data(), im.data());
            double whole = 0.0;
            for (std::size_t k = 0; k < bins; ++k)
                whole += re[k] = re[k] * re[k] + im[k] * im[k];
            all[i] = (float) whole;
            for (std::size_t b = 0; b < bands; ++b)
                power[i * bands + b] = std::inner_product (re.begin() + spans[b].first, re.begin() + spans[b].second, bank.begin() + (std::ptrdiff_t) (b * bins) + spans[b].first, 0.0f);
        }
    };
    auto half = std::async (std::launch::async, look, looks / 2, looks);
    look (0, looks / 2);
    half.get();
    const double top = quantileOf (all, 0.95) + 1.0e-12, least = top * std::pow (10.0, -3.5);
    const bool some = std::count_if (all.begin(), all.end(), [least] (float e) { return e > least; }) > 8;
    std::array<double, (std::size_t) kMouthBands> mean {}, spread {};
    double count = 0.0;
    for (std::size_t i = 0; i < looks; ++i)
        for (std::size_t b = 0; b < bands; ++b)
        {
            auto& v = power[i * bands + b];
            v = (float) std::log (v + top * 1.0e-9);
            if (some && all[i] <= least)
                continue;
            count += b == 0 ? 1.0 : 0.0;
            mean[b] += v;
            spread[b] += (double) v * v;
        }
    double usual = 0.0;
    for (std::size_t b = 0; b < bands; ++b)
    {
        mean[b] /= count;
        spread[b] = std::sqrt (std::max (0.0, spread[b] / count - mean[b] * mean[b]));
        usual += spread[b] / kMouthBands;
    }
    for (std::size_t i = first * kLooks; i < looks; ++i)
        for (std::size_t s = 0; s < (std::size_t) kShapes; ++s)
        {
            double sum = 0.0;
            for (std::size_t b = 0; b < bands; ++b)
                sum += std::clamp ((power[i * bands + b] - mean[b]) / std::max ({ spread[b], 0.5 * usual, 0.2 }), -4.0, 4.0) * std::cos (0.5 * kTurn / kMouthBands * (double) s * ((double) b + 0.5));
            out[i / kLooks * (std::size_t) kMouth + i % kLooks * (std::size_t) kShapes + s] = (float) (sum * (s == 0 ? 1.0 : 2.0) / kMouthBands * larger[s]);
        }

    // ---- breath ----
    constexpr int kShortest = 23, kLongest = 229, kLags = kLongest + 3;
    lowest.get();
    others.get();
    std::vector<float> own ((std::size_t) rows), frame ((std::size_t) (kLong + kLags));
    std::vector<std::array<float, 3>> like ((std::size_t) rows);
    for (int t = 0; t < rows; ++t)
    {
        const auto at = (std::ptrdiff_t) std::nearbyint ((t + 0.5) / rows * (double) n);
        std::array<double, (std::size_t) kLags> q {};
        int period = kShortest;
        for (std::size_t p = 0; p < region.size(); ++p)
        {
            for (std::size_t i = 0; i < frame.size(); ++i)
            {
                const auto k = at - kLong / 2 + (std::ptrdiff_t) i;
                frame[i] = k >= 0 && k < n ? region[p][(std::size_t) k] : 0.0f;
            }
            const double mine = std::inner_product (frame.begin(), frame.begin() + kLong, frame.begin(), 0.0);
            if ((std::size_t) t < first) // only how loud he is there counts for the others
            {
                own[(std::size_t) t] = (float) mine;
                break;
            }
            const auto likeness = [&] (int lag) {
                double e = 0.0, r = 0.0;
                for (int i = 0; i < kLong; ++i)
                {
                    const double b = frame[(std::size_t) (i + lag)];
                    r += frame[(std::size_t) i] * b;
                    e += b * b;
                }
                return r / std::sqrt (mine * e + 1.0e-12);
            };
            if (p == 0)
            {
                own[(std::size_t) t] = (float) mine;
                for (int lag = 0; lag < kLags; ++lag)
                    q[(std::size_t) lag] = likeness (lag);
                const double most = *std::max_element (q.begin() + kShortest, q.begin() + kLongest + 1);
                period = kShortest;
                while (period < kLongest && q[(std::size_t) period] <= 0.92 * most)
                    ++period;
                if (q[(std::size_t) period] <= 0.92 * most)
                    period = kShortest; // most is negative: nothing repeats itself
                int best = -2;
                for (int k = -2; k < 7; ++k)
                    if (q[(std::size_t) std::min (period + k, kLags - 1)] > q[(std::size_t) std::min (period + best, kLags - 1)])
                        best = k;
                period += best;
            }
            double v = -1.0;
            for (int k = -2; k < 3; ++k)
            {
                const int lag = std::clamp (period + k, 0, kLags - 1);
                v = std::max (v, p == 0 ? q[(std::size_t) lag] : likeness (lag));
            }
            like[(std::size_t) t][p] = (float) std::clamp (v, 0.0, 1.0);
        }
    }
    const double sound = quantileOf (own, 0.95) * std::pow (10.0, -3.5);
    for (std::size_t t = 0; t < (std::size_t) rows; ++t)
        for (std::size_t p = 0; p < 3; ++p)
            out[t * (std::size_t) kMouth + (std::size_t) (kLooks * kShapes) + p] = own[t] > sound ? like[t][p] : 0.0f;
    return out;
}
} // namespace zygote::large
