#include "Large/Natural.h"

#include "DSP/Core/Fft.h"
#include "Large/Sha256.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <future>
#include <numeric>
#include <random>

namespace zygote::large
{
namespace
{
constexpr double kRate = 44100.0, kHop = 512.0, kFrame = kHop / kRate; // seconds a row of the spectrogram
constexpr int kBands = 128, kWindow = 2580, kLap = 16;                  // rows that the network sees at once (30 s), rows in which two windows pass into each other
constexpr int kApart = 48;                                                      // rows of silence between two attempts
constexpr double kKept = 20.0;                                          // seconds of the voice beside every phrase
constexpr std::size_t kWords = Heard::kWords;

/** As numpy's: straight lines between the sorted values. */
double quantile (std::vector<float> v, double q)
{
    if (v.empty())
        return 0.0;
    std::sort (v.begin(), v.end());
    const double p = q * (double) (v.size() - 1);
    const auto i = (std::size_t) p;
    return i + 1 < v.size() ? v[i] + (p - (double) i) * (v[i + 1] - v[i]) : v[i];
}

/** Loudness of every 20 ms at 16 kHz, dB. */
std::vector<float> loudness (const std::vector<float>& slow)
{
    std::vector<float> e (slow.size() / 320);
    for (std::size_t i = 0; i < e.size(); ++i)
    {
        double sum = 0.0;
        for (std::size_t k = 0; k < 320; ++k)
            sum += (double) slow[i * 320 + k] * slow[i * 320 + k];
        e[i] = (float) (10.0 * std::log10 (sum / 320.0 + 1.0e-10));
    }
    return e;
}

std::vector<float> smoothed (const std::vector<float>& v, int reach)
{
    std::vector<float> out (v.size());
    for (int i = 0; i < (int) v.size(); ++i)
    {
        double sum = 0.0;
        for (int k = std::max (0, i - reach); k <= std::min ((int) v.size() - 1, i + reach); ++k)
            sum += v[(std::size_t) k];
        out[(std::size_t) i] = (float) (sum / (2 * reach + 1));
    }
    return out;
}

std::vector<float> voicedOf (const std::vector<float>& hz)
{
    std::vector<float> v;
    for (const auto f : hz)
        if (f > 1.0f)
            v.push_back (f);
    return v;
}

} // namespace

float noteAt (const std::vector<float>& hz, double row, double after, double octaves)
{
    static const double low = 1127.0 * std::log (1.0 + 50.0 / 700.0), high = 1127.0 * std::log (1.0 + 1100.0 / 700.0);
    if (hz.size() < 2)
        return 1.0f;
    const double t = std::clamp ((row + 0.5) * kFrame * 100.0 + 0.1 * after, 0.0, (double) hz.size() - 1.001);
    const auto i = (std::size_t) t;
    const double u = t - (double) i, x = hz[i], y = hz[i + 1];
    double f = x > 1.0 && y > 1.0 ? std::exp (std::log (x) * (1.0 - u) + std::log (y) * u) : u < 0.5 ? x : y;
    if (f <= 1.0)
        return 1.0f;
    f *= std::exp2 (octaves);
    return (float) std::clamp ((1127.0 * std::log (1.0 + f / 700.0) - low) * 254.0 / (high - low) + 1.0, 1.0, 254.999);
}

namespace
{
/** What the network is told about n rows: words and pitch, before the guide has read them. The words are laid over the rows as in its lessons, where a piece of
    n rows has one row of words more than would fit into its time. */
struct Told
{
    std::vector<float> words, notes;
    Told (const Heard& h, int from, int n, double after, double octaves)
    {
        const auto last = (std::ptrdiff_t) (h.words.size() / kWords) - 1, first = (std::ptrdiff_t) (from * kFrame * 50.0);
        const double each = kFrame * 50.0 + 1.0 / std::max (1, n);
        words.reserve ((std::size_t) n * kWords);
        for (int i = 0; i < n; ++i)
        {
            const auto k = std::clamp<std::ptrdiff_t> (first + (std::ptrdiff_t) (i * each), 0, last) * (std::ptrdiff_t) kWords;
            words.insert (words.end(), h.words.begin() + k, h.words.begin() + k + (std::ptrdiff_t) kWords);
            notes.push_back (noteAt (h.hz, from + i, after, octaves));
        }
    }
};
} // namespace

bool hear (LargeNets& nets, const std::vector<float>& x44, Heard& out, const Progress& progress, std::string& error, bool ruined, const Script* script)
{
    const auto going = [&] (double from, double to) { return [&progress, from, to] (double p) { return progress == nullptr || progress (from + (to - from) * p); }; };
    out.slow = resample (x44, kRate, 16000.0, true);
    out.look = melForSound (x44);
    out.seen = mouthOf (out.slow, out.look.frames);
    std::vector<voice::PitchHint> hints;
    if (! nets.words (out.slow, out.words, going (0.0, 0.6), error, ruined, script) || ! nets.pitch (out.slow, hints, going (0.6, 1.0), error))
        return false;
    out.hz.resize (hints.size());
    out.sure.resize (hints.size());
    std::transform (hints.begin(), hints.end(), out.hz.begin(), [] (const auto& h) { return h.hz; });
    std::transform (hints.begin(), hints.end(), out.sure.begin(), [] (const auto& h) { return h.sure; });
    return true;
}

double evenOut (std::vector<float>& x44)
{
    // Butterworth of the third order: one pole alone, two together with Q = 1.
    const double w = std::tan (3.141592653589793 * 45.0 / kRate), one = 1.0 / (1.0 + w), two = 1.0 / (1.0 + w + w * w);
    const auto n = (std::ptrdiff_t) x44.size(), pad = std::min<std::ptrdiff_t> (n - 1, 4410);
    if (n < 2)
        return -120.0;
    std::vector<double> y ((std::size_t) (n + 2 * pad));
    for (std::ptrdiff_t i = 0; i < (std::ptrdiff_t) y.size(); ++i) // mirrored at both ends
    {
        const auto k = i - pad;
        y[(std::size_t) i] = x44[(std::size_t) (k < 0 ? -k : k >= n ? 2 * n - 2 - k : k)];
    }
    for (int way = 0; way < 2; ++way)
    {
        double a = y[0], b = 0.0, c1 = 0.0, c2 = 0.0, d1 = 0.0, d2 = 0.0;
        for (auto& v : y)
        {
            const double u = one * (v - a - (w - 1.0) * b);
            a = v;
            b = u;
            const double z = two * (u - 2.0 * c1 + c2 - 2.0 * (w * w - 1.0) * d1 - (1.0 - w + w * w) * d2);
            c2 = c1;
            c1 = u;
            d2 = d1;
            d1 = z;
            v = z;
        }
        std::reverse (y.begin(), y.end());
    }
    std::vector<double> loud;
    for (std::ptrdiff_t i = 0; i + 882 <= n || loud.empty(); i += 882)
    {
        double e = 0.0;
        for (std::ptrdiff_t j = i; j < std::min (n, i + 882); ++j)
            e += y[(std::size_t) (j + pad)] * y[(std::size_t) (j + pad)];
        loud.push_back (e / 882.0);
    }
    const auto at = loud.begin() + (std::ptrdiff_t) (0.95 * (double) (loud.size() - 1));
    std::nth_element (loud.begin(), at, loud.end());
    const double was = 10.0 * std::log10 (*at + 1.0e-12), gain = was > -75.0 ? std::pow (10.0, std::min (40.0, -20.0 - was) / 20.0) : 1.0;
    for (std::ptrdiff_t i = 0; i < n; ++i)
        x44[(std::size_t) i] = (float) (gain * y[(std::size_t) (i + pad)]);
    return was;
}

bool NaturalVoice::make (LargeNets& nets, std::vector<float> x44, NaturalVoice& out, const Progress& progress, std::string& error, bool ruined, const Script* script)
{
    x44.resize (std::min (x44.size(), (std::size_t) (kLongest * kRate)));
    if (x44.size() < (std::size_t) kRate)
    {
        error = "The voice needs a second of recording at the least.";
        return false;
    }
    const auto going = [&] (double from, double to) { return [&progress, from, to] (double p) { return progress == nullptr || progress (from + (to - from) * p); }; };
    evenOut (x44);
    out.colours = coloursOf (x44);
    out.room[0] = (float) roomOf (x44, kRate);
    return hear (nets, x44, out.heard, going (0.0, 0.8), error, ruined, script) && nets.who (out.heard.slow, out.who, going (0.8, 1.0), error);
}

namespace
{
constexpr std::string_view kMark = "zygote heard 6\n";

/** Everything of a voice, one array after the other. */
template <typename V, typename F>
bool eachOf (V& v, F&& f)
{
    return f (v.heard.slow) && f (v.heard.words) && f (v.heard.hz) && f (v.heard.sure) && f (v.heard.look.rows) && f (v.heard.seen) && f (v.who) && f (v.colours) && f (v.room);
}
} // namespace

std::string NaturalVoice::keyFor (const LargeNets& nets, const std::vector<float>& x44)
{
    Sha256 h;
    for (const char* n : { "whisper", "rmvpe", "campplus" })
    {
        const auto t = nets.table (n);
        h.add (t.data(), t.size());
    }
    h.add (x44.data(), x44.size() * sizeof (float));
    return h.finish();
}

bool NaturalVoice::store (const std::filesystem::path& file, std::string_view key) const
{
    auto part = file;
    part += ".part";
    std::error_code ec;
    {
        std::ofstream out (part, std::ios::binary | std::ios::trunc);
        Sha256 sum;
        const auto put = [&] (const void* p, std::size_t n) {
            out.write (static_cast<const char*> (p), (std::streamsize) n);
            sum.add (p, n);
        };
        put (kMark.data(), kMark.size());
        put (key.data(), key.size());
        (void) eachOf (*this, [&] (const auto& a) {
            const std::uint64_t n = a.size();
            put (&n, sizeof (n));
            put (a.data(), a.size() * sizeof (a[0]));
            return true;
        });
        const auto end = sum.finish();
        out.write (end.data(), (std::streamsize) end.size());
        if (! out.flush())
        {
            out.close();
            std::filesystem::remove (part, ec);
            return false;
        }
    }
    std::filesystem::rename (part, file, ec);
    if (ec)
        std::filesystem::remove (part, ec);
    return ! ec;
}

bool NaturalVoice::load (const std::filesystem::path& file, std::string_view key, NaturalVoice& out)
{
    std::ifstream in (file, std::ios::binary);
    std::error_code ec;
    const auto size = std::filesystem::file_size (file, ec);
    Sha256 sum;
    const auto take = [&] (void* p, std::size_t n) {
        if (! in.read (static_cast<char*> (p), (std::streamsize) n))
            return false;
        sum.add (p, n);
        return true;
    };
    std::string mark (kMark.size(), 0), known (key.size(), 0), end (64, 0);
    if (ec || ! in || ! take (mark.data(), mark.size()) || mark != kMark || ! take (known.data(), known.size()) || known != key)
        return false;
    NaturalVoice v;
    const bool whole = eachOf (v, [&] (auto& a) {
        std::uint64_t n = 0;
        if (! take (&n, sizeof (n)) || n > size / sizeof (a[0]))
            return false;
        if constexpr (requires { a.resize (1); })
            a.resize ((std::size_t) n);
        return n == a.size() && take (a.data(), a.size() * sizeof (a[0]));
    });
    if (! whole || ! in.read (end.data(), (std::streamsize) end.size()) || end != sum.finish() || v.heard.look.rows.size() % kBands != 0 || v.heard.words.size() % kWords != 0)
        return false;
    v.heard.look.bands = kBands;
    v.heard.look.frames = (int) (v.heard.look.rows.size() / kBands);
    out = std::move (v);
    return true;
}

double held (const std::vector<float>& hz)
{
    constexpr int kCalm = 21, kRest = 20, kSpan = kCalm + kRest - 1;
    const int n = (int) hz.size();
    const auto count = std::count_if (hz.begin(), hz.end(), [] (float f) { return f > 1.0f; });
    if (count < 50 || n < 2 * kSpan)
        return 0.0;
    std::vector<double> cents ((std::size_t) n), mean ((std::size_t) (n - kCalm + 1));
    for (std::size_t i = 0; i < hz.size(); ++i)
        cents[i] = 1200.0 * std::log2 (std::max (1.0, (double) hz[i]));
    for (std::size_t i = 0; i < mean.size(); ++i)
        mean[i] = std::accumulate (cents.begin() + (std::ptrdiff_t) i, cents.begin() + (std::ptrdiff_t) i + kCalm, 0.0) / kCalm;
    std::vector<char> still ((std::size_t) n, 0);
    for (int i = 0; i + kSpan <= n; ++i)
    {
        const auto [lo, hi] = std::minmax_element (mean.begin() + i, mean.begin() + i + kRest);
        if (*hi - *lo < 80.0 && std::all_of (hz.begin() + i, hz.begin() + i + kSpan, [] (float f) { return f > 1.0f; }))
            std::fill_n (still.begin() + i, kSpan, (char) 1);
    }
    std::ptrdiff_t both = 0;
    for (std::size_t i = 0; i < hz.size(); ++i)
        both += still[i] != 0 && hz[i] > 1.0f;
    return (double) both / (double) count;
}

std::vector<float> sungOf (const std::vector<float>& hz, const std::vector<float>& sure)
{
    constexpr double kCertain = 0.4, kLeast = 0.06, kJump = 1.5; // semitones in 10 ms
    const auto on = [&] (std::size_t i) { return hz[i] > 1.0f && i < sure.size() && sure[i] > kLeast; };
    std::vector<float> out (hz.size(), 0.0f);
    for (std::size_t i = 0; i < hz.size();)
    {
        if (! on (i))
        {
            ++i;
            continue;
        }
        std::size_t j = i + 1;
        while (j < hz.size() && on (j) && std::abs (12.0 * std::log2 ((double) hz[j] / hz[j - 1])) < kJump)
            ++j;
        if (std::any_of (sure.begin() + (std::ptrdiff_t) i, sure.begin() + (std::ptrdiff_t) j, [] (float s) { return s >= kCertain; }))
            std::copy (hz.begin() + (std::ptrdiff_t) i, hz.begin() + (std::ptrdiff_t) j, out.begin() + (std::ptrdiff_t) i);
        i = j;
    }
    return out;
}

std::vector<float> glided (const std::vector<float>& x, double width)
{
    const int n = (int) x.size(), far = (int) (3.0 * width);
    if (n == 0 || far < 1)
        return x;
    std::vector<double> bell ((std::size_t) far + 1);
    double sum = 0.0;
    for (int k = 0; k <= far; ++k)
        sum += (bell[(std::size_t) k] = std::exp (-0.5 * (k / width) * (k / width))) * (k == 0 ? 1.0 : 2.0);
    std::vector<float> y (x.size());
    for (int t = 0; t < n; ++t)
    {
        double v = 0.0;
        for (int k = -far; k <= far; ++k)
            v += bell[(std::size_t) std::abs (k)] * x[(std::size_t) std::clamp (t + k, 0, n - 1)];
        y[(std::size_t) t] = (float) (v / sum);
    }
    return y;
}

std::vector<float> bridgedOf (std::vector<float> hz, const std::vector<float>& slow)
{
    constexpr int kSize = 512, kLongest = 16;
    const auto n = std::min (hz.size(), slow.size() / 160 + 1);
    voice::RealFft fft;
    fft.prepare (kSize);
    std::vector<float> piece ((std::size_t) kSize), re ((std::size_t) fft.numBins()), im (re.size()), low (n), high (n);
    for (std::size_t t = 0; t < n; ++t)
    {
        for (int i = 0; i < kSize; ++i)
        {
            const auto at = (std::ptrdiff_t) t * 160 - kSize / 2 + i;
            piece[(std::size_t) i] = at >= 0 && at < (std::ptrdiff_t) slow.size() ? slow[(std::size_t) at] * (float) (0.5 - 0.5 * std::cos (6.283185307179586 * i / (kSize - 1))) : 0.0f;
        }
        fft.forward (piece.data(), re.data(), im.data());
        double below = 1.0e-9, above = 1.0e-9;
        for (std::size_t k = 0; k < re.size(); ++k)
        {
            const double f = (double) k * 16000.0 / kSize, e = (double) re[k] * re[k] + (double) im[k] * im[k];
            below += f >= 70.0 && f < 400.0 ? e : 0.0;
            above += f >= 1000.0 && f < 8000.0 ? e : 0.0;
        }
        low[t] = (float) (10.0 * std::log10 (below));
        high[t] = (float) (10.0 * std::log10 (above));
    }
    const double least = n > 0 ? quantile (low, 0.95) - 32.0 : 0.0;
    for (std::size_t i = 0; i < n;)
    {
        if (hz[i] > 1.0f)
        {
            ++i;
            continue;
        }
        std::size_t j = i;
        while (j < n && hz[j] <= 1.0f)
            ++j;
        if (i > 0 && j < n && j - i <= (std::size_t) kLongest && std::abs (std::log2 ((double) hz[j] / hz[i - 1])) < 0.6)
            for (std::size_t t = i; t < j; ++t)
                if (low[t] > least && low[t] > high[t] + 9.0f)
                    hz[t] = (float) (hz[i - 1] * std::pow ((double) hz[j] / hz[i - 1], (double) (t - i + 1) / (double) (j - i + 1)));
        i = j;
    }
    return hz;
}

std::vector<float> consonantsOf (const std::vector<float>& x, int rows)
{
    constexpr int kSize = 1024, kStep = 512;
    voice::RealFft fft;
    fft.prepare (kSize);
    std::vector<float> piece (kSize), re ((std::size_t) fft.numBins()), im (re.size()), high ((std::size_t) std::max (0, rows)), whole (high.size());
    for (int t = 0; t < rows; ++t)
    {
        const std::ptrdiff_t from = (std::ptrdiff_t) t * kStep + kStep / 2 - kSize / 2;
        for (int i = 0; i < kSize; ++i)
        {
            const auto at = from + i;
            piece[(std::size_t) i] = at >= 0 && at < (std::ptrdiff_t) x.size() ? x[(std::size_t) at] * (float) (0.5 - 0.5 * std::cos (6.283185307179586 * i / (kSize - 1))) : 0.0f;
        }
        fft.forward (piece.data(), re.data(), im.data());
        double h = 0.0, w = 0.0;
        for (std::size_t k = 0; k < re.size(); ++k)
            if (const double hz = (double) k * kRate / kSize; hz > 100.0 && hz < 10000.0)
            {
                const double e = (double) re[k] * re[k] + (double) im[k] * im[k];
                w += e;
                h += hz > 4000.0 ? e : 0.0;
            }
        high[(std::size_t) t] = (float) (10.0 * std::log10 (h + 1.0e-9));
        whole[(std::size_t) t] = (float) (10.0 * std::log10 (w + 1.0e-9));
    }
    const double loud = quantile (whole, 0.95);
    std::vector<float> usual;
    for (std::size_t t = 0; t < high.size(); ++t)
        if (whole[t] > loud - 25.0)
            usual.push_back (high[t]);
    const double middle = quantile (usual, 0.5);
    const auto step = [] (double z) { return 1.0 / (1.0 + std::exp (-std::clamp (z, -30.0, 30.0))); };
    std::vector<float> c (high.size()), out (high.size());
    for (std::size_t t = 0; t < c.size(); ++t)
        c[t] = (float) (step (high[t] - middle - 5.0) * step ((high[t] - whole[t] + 15.0) / 1.5) * step ((whole[t] - loud + 32.0) / 2.0));
    for (std::size_t t = 0; t < c.size(); ++t)
        out[t] = std::max ({ c[t], t > 0 ? c[t - 1] : 0.0f, t + 1 < c.size() ? c[t + 1] : 0.0f });
    return out;
}

void breathe (const std::vector<float>& performer, std::vector<float>& y, double share, unsigned seed)
{
    constexpr int kSize = 256, kStep = 64, kBins = kSize / 2 + 1;
    const int rows = (int) (std::min (performer.size(), y.size()) / 512);
    if (rows < 8 || share <= 0.0)
        return;
    const auto length = (std::size_t) rows * 512u;
    const auto seenIn = [&] (const std::vector<float>& x) { return mouthOf (resample ({ x.begin(), x.begin() + (std::ptrdiff_t) length }, kRate, 16000.0), rows); };
    const auto his = seenIn (performer), ours = seenIn (y);
    const auto like = [] (const std::vector<float>& v, int t, int region) { return (double) v[(std::size_t) (t * kMouth + kMouth - 3 + region)]; };
    std::vector<double> on ((std::size_t) rows);
    for (int t = 0; t < rows; ++t)
        on[(std::size_t) t] = like (his, t, 0) > 0.75 && like (ours, t, 0) > 0.75 ? 1.0 : 0.0;
    // The course of both, not the chance of one moment: else half of what separates two equal measures would count.
    std::array<std::vector<double>, 2> part;
    for (int region = 0; region < 2; ++region)
    {
        auto& s = part[(std::size_t) region];
        s.assign ((std::size_t) rows, 0.0);
        for (int t = 0; t < rows; ++t)
        {
            if (on[(std::size_t) t] < 0.5)
                continue;
            double p = 0.0, q = 0.0;
            for (int k = -24; k <= 24; ++k)
            {
                const int i = t + k < 0 ? -(t + k) - 1 : t + k >= rows ? 2 * rows - 1 - (t + k) : t + k;
                if (i < 0 || i >= rows)
                    continue;
                const double w = std::exp (-0.5 * k * k / 36.0) * on[(std::size_t) i];
                p += w * like (his, i, region + 1);
                q += w * like (ours, i, region + 1);
            }
            s[(std::size_t) t] = share * std::clamp (1.0 - p / std::max (q, 1.0e-9), 0.0, 0.6);
        }
    }
    std::array<double, (std::size_t) kBins> low {}, high {};
    for (int b = 0; b < kBins; ++b)
    {
        const auto up = [f = b * kRate / kSize] (double from) { return std::clamp ((f - from) / 400.0 + 0.5, 0.0, 1.0); };
        low[(std::size_t) b] = up (1500.0) - up (3500.0);
        high[(std::size_t) b] = up (3500.0);
    }
    std::array<float, (std::size_t) kSize> window {}, piece {};
    double area = 0.0;
    for (int i = 0; i < kSize; ++i)
    {
        window[(std::size_t) i] = (float) (0.5 - 0.5 * std::cos (6.283185307179586 * i / kSize));
        area += (double) window[(std::size_t) i] * window[(std::size_t) i];
    }
    voice::RealFft fft;
    fft.prepare (kSize);
    std::mt19937 rng (seed + 7u);
    std::normal_distribution<float> normal;
    std::vector<float> noise (y.size());
    for (auto& v : noise)
        v = normal (rng);
    const int frames = (int) (y.size() / kStep) + 5;
    const auto spectrum = [&] (const std::vector<float>& x, int k, float* re, float* im) {
        for (int i = 0; i < kSize; ++i)
        {
            const auto at = (std::ptrdiff_t) k * kStep - kSize + i;
            piece[(std::size_t) i] = at >= 0 && at < (std::ptrdiff_t) x.size() ? x[(std::size_t) at] * window[(std::size_t) i] : 0.0f;
        }
        fft.forward (piece.data(), re, im);
    };
    using Line = std::array<float, (std::size_t) kBins>;
    std::vector<Line> re ((std::size_t) frames), im (re.size());
    for (int k = 0; k < frames; ++k)
        spectrum (y, k, re[(std::size_t) k].data(), im[(std::size_t) k].data());
    std::vector<double> out (y.size(), 0.0), weight (y.size(), 0.0);
    Line nr {}, ni {}, yr {}, yi {};
    for (int k = 0; k < frames; ++k)
    {
        const double at = std::clamp ((k * kStep - kSize / 2) / 512.0 - 0.5, 0.0, (double) (rows - 1));
        const auto i = (std::size_t) at, j = std::min (i + 1, (std::size_t) rows - 1);
        const double u = at - (double) i, a1 = part[0][i] * (1.0 - u) + part[0][j] * u, a2 = part[1][i] * (1.0 - u) + part[1][j] * u;
        spectrum (noise, k, nr.data(), ni.data());
        for (int b = 0; b < kBins; ++b)
        {
            const double a = a1 * low[(std::size_t) b] + a2 * high[(std::size_t) b];
            double e = 0.0;
            if (a > 0.0)
                for (int r = -1; r <= 1; ++r)
                    for (int c = -1; c <= 1; ++c)
                    {
                        const auto line = (std::size_t) std::clamp (k + r, 0, frames - 1), bin = (std::size_t) std::clamp (b + c, 0, kBins - 1);
                        e += ((double) re[line][bin] * re[line][bin] + (double) im[line][bin] * im[line][bin]) / 9.0;
                    }
            const double stays = std::sqrt (1.0 - a), comes = std::sqrt (a * e / area);
            yr[(std::size_t) b] = (float) (stays * re[(std::size_t) k][(std::size_t) b] + comes * nr[(std::size_t) b]);
            yi[(std::size_t) b] = (float) (stays * im[(std::size_t) k][(std::size_t) b] + comes * ni[(std::size_t) b]);
        }
        fft.inverse (yr.data(), yi.data(), piece.data());
        for (int s = 0; s < kSize; ++s)
            if (const auto to = (std::ptrdiff_t) k * kStep - kSize + s; to >= 0 && to < (std::ptrdiff_t) y.size())
            {
                out[(std::size_t) to] += (double) piece[(std::size_t) s] * window[(std::size_t) s];
                weight[(std::size_t) to] += (double) window[(std::size_t) s] * window[(std::size_t) s];
            }
    }
    for (std::size_t i = 0; i < y.size(); ++i)
        y[i] = (float) (out[i] / std::max (weight[i], 1.0e-3));
}

namespace
{
/** A sound cut into pieces of 5.8 ms, four at every moment, and put together again. */
struct Pieces
{
    static constexpr int kSize = 256, kStep = 64, kBins = kSize / 2 + 1;
    using Line = std::array<float, (std::size_t) kBins>;
    Pieces()
    {
        fft.prepare (kSize);
        for (int i = 0; i < kSize; ++i)
            window[(std::size_t) i] = (float) (0.5 - 0.5 * std::cos (6.283185307179586 * i / kSize));
    }
    static int count (std::size_t samples) { return (int) (samples / kStep) + 5; }
    const std::array<float, (std::size_t) kSize>& cut (const std::vector<float>& x, int k)
    {
        for (int i = 0; i < kSize; ++i)
        {
            const auto at = (std::ptrdiff_t) k * kStep - kSize + i;
            piece[(std::size_t) i] = at >= 0 && at < (std::ptrdiff_t) x.size() ? x[(std::size_t) at] * window[(std::size_t) i] : 0.0f;
        }
        return piece;
    }
    void add (const float* p, int k, std::vector<double>& out, std::vector<double>* weight) const
    {
        for (int i = 0; i < kSize; ++i)
            if (const auto to = (std::ptrdiff_t) k * kStep - kSize + i; to >= 0 && to < (std::ptrdiff_t) out.size())
            {
                out[(std::size_t) to] += (double) p[i] * window[(std::size_t) i];
                if (weight != nullptr)
                    (*weight)[(std::size_t) to] += (double) window[(std::size_t) i] * window[(std::size_t) i];
            }
    }
    voice::RealFft fft;
    std::array<float, (std::size_t) kSize> window {}, piece {};
};

/** Butterworth, second order, 150 Hz, once forwards and once backwards: what is under it. */
std::vector<float> under150 (const std::vector<float>& x)
{
    const double w = std::tan (3.141592653589793 * 150.0 / kRate), n = 1.0 / (1.0 + std::sqrt (2.0) * w + w * w), b0 = w * w * n, a1 = 2.0 * (w * w - 1.0) * n, a2 = (1.0 - std::sqrt (2.0) * w + w * w) * n;
    std::vector<double> y (x.begin(), x.end());
    for (int way = 0; way < 2; ++way)
    {
        double x1 = y.empty() ? 0.0 : y[0], x2 = x1, y1 = x1, y2 = x1;
        for (auto& v : y)
        {
            const double z = b0 * (v + 2.0 * x1 + x2) - a1 * y1 - a2 * y2;
            x2 = x1;
            x1 = v;
            y2 = y1;
            y1 = z;
            v = z;
        }
        std::reverse (y.begin(), y.end());
    }
    std::vector<float> out (y.size());
    std::transform (y.begin(), y.end(), out.begin(), [] (double v) { return (float) v; });
    return out;
}
} // namespace

void clicks (const std::vector<float>& performer, std::vector<float>& y, std::size_t needed)
{
    constexpr int kRegions = 4;
    if (std::min (performer.size(), y.size()) < 4096)
        return;
    using Four = std::array<double, (std::size_t) kRegions>;
    struct Heard4
    {
        std::vector<float> low, rest;
        std::vector<Four> loud;
        double top = 1.0e-12;
    };
    const auto listen = [] (const std::vector<float>& x, std::size_t length) {
        Pieces pieces;
        Heard4 h;
        h.low = under150 ({ x.begin(), x.begin() + (std::ptrdiff_t) length });
        h.rest.resize (length);
        for (std::size_t i = 0; i < length; ++i)
            h.rest[i] = x[i] - h.low[i];
        const int n = Pieces::count (length);
        std::vector<Four> e ((std::size_t) n);
        std::vector<double> all ((std::size_t) n);
        Pieces::Line re {}, im {};
        const auto energy = [] (const auto& p) { return std::inner_product (p.begin(), p.end(), p.begin(), 0.0); };
        for (int k = 0; k < n; ++k)
        {
            auto& f = e[(std::size_t) k];
            f[0] = energy (pieces.cut (h.low, k));
            pieces.fft.forward (pieces.cut (h.rest, k).data(), re.data(), im.data());
            for (int b = 1; b < Pieces::kBins; ++b)
            {
                const double hz = b * kRate / Pieces::kSize;
                if (hz >= 150.0 && hz < 16000.0)
                    f[hz < 1000.0 ? 1u : hz < 4000.0 ? 2u : 3u] += (double) re[(std::size_t) b] * re[(std::size_t) b] + (double) im[(std::size_t) b] * im[(std::size_t) b];
            }
            all[(std::size_t) k] = energy (pieces.cut (x, k));
        }
        h.loud.resize ((std::size_t) n);
        for (int k = 0; k < n; ++k)
            for (std::size_t r = 0; r < (std::size_t) kRegions; ++r)
                h.loud[(std::size_t) k][r] = (e[(std::size_t) std::max (0, k - 1)][r] + e[(std::size_t) k][r] + e[(std::size_t) std::min (n - 1, k + 1)][r]) / 3.0;
        std::vector<float> slow ((std::size_t) n);
        for (int k = 0; k < n; ++k)
        {
            double sum = 0.0;
            for (int i = -7; i < 7; ++i)
                sum += k + i >= 0 && k + i < n ? all[(std::size_t) (k + i)] : 0.0;
            slow[(std::size_t) k] = (float) (sum / 14.0);
        }
        h.top += quantile (slow, 0.95);
        return h;
    };
    auto beside_ = std::async (std::launch::async, listen, std::cref (performer), std::min (performer.size(), y.size()));
    const auto ours = listen (y, y.size()), his = beside_.get();
    const int n = (int) ours.loud.size();
    std::vector<Four> sum ((std::size_t) n + 1), gain ((std::size_t) n);
    for (int k = 0; k < n; ++k)
        for (std::size_t r = 0; r < (std::size_t) kRegions; ++r)
            sum[(std::size_t) k + 1][r] = sum[(std::size_t) k][r] + ours.loud[(std::size_t) k][r];
    const double six = std::pow (10.0, 0.6), three = std::pow (10.0, 0.3);
    bool any = false;
    for (int k = 0; k < n; ++k)
        for (std::size_t r = 0; r < (std::size_t) kRegions; ++r)
        {
            const auto mean = [&] (int a, int b) {
                a = std::clamp (a, 0, n);
                b = std::clamp (b, 0, n);
                return (sum[(std::size_t) b][r] - sum[(std::size_t) a][r]) / std::max (1, b - a);
            };
            const double p = ours.loud[(std::size_t) k][r], beside = std::max (mean (k - 28, k - 3), mean (k + 4, k + 29));
            auto& g = gain[(std::size_t) k][r];
            g = 1.0;
            if (p <= beside * six || p <= ours.top * 1.0e-5)
                continue;
            double most = 0.0;
            for (int i = std::max (0, k - 14); i <= std::min ((int) his.loud.size() - 1, k + 14); ++i)
                most = std::max (most, his.loud[(std::size_t) i][r]);
            g = std::min (1.0, std::sqrt (std::max (beside * six, most * ours.top / his.top * three) / p));
            any = any || g < 0.999;
        }
    if (! any)
        return;
    std::array<std::array<double, (std::size_t) Pieces::kBins>, 3> share {};
    for (int b = 0; b < Pieces::kBins; ++b)
    {
        const auto up = [f = std::max (1.0, b * kRate / Pieces::kSize)] (double from) { return std::clamp (std::log2 (f / from) / 0.5 + 0.5, 0.0, 1.0); };
        share[0][(std::size_t) b] = 1.0 - up (1000.0);
        share[1][(std::size_t) b] = up (1000.0) - up (4000.0);
        share[2][(std::size_t) b] = up (4000.0);
    }
    const auto start = y.size() - std::min (needed, y.size());
    std::vector<double> out (y.size(), 0.0), weight (y.size(), 0.0);
    Pieces pieces;
    Pieces::Line re {}, im {};
    std::array<float, (std::size_t) Pieces::kSize> back {};
    for (int k = (int) (start / Pieces::kStep); k < n; ++k) // the earlier ones end before that
    {
        Four g = gain[(std::size_t) k];
        for (std::size_t r = 0; r < (std::size_t) kRegions; ++r)
            g[r] = std::min ({ g[r], k > 0 ? gain[(std::size_t) k - 1][r] : 1.0, k + 1 < n ? gain[(std::size_t) k + 1][r] : 1.0 });
        pieces.fft.forward (pieces.cut (ours.rest, k).data(), re.data(), im.data());
        for (std::size_t b = 0; b < (std::size_t) Pieces::kBins; ++b)
        {
            const auto v = (float) std::exp (std::log (std::max (g[1], 1.0e-3)) * share[0][b] + std::log (std::max (g[2], 1.0e-3)) * share[1][b] + std::log (std::max (g[3], 1.0e-3)) * share[2][b]);
            re[b] *= v;
            im[b] *= v;
        }
        pieces.fft.inverse (re.data(), im.data(), back.data());
        const auto& low = pieces.cut (ours.low, k);
        for (std::size_t i = 0; i < back.size(); ++i)
            back[i] += (float) g[0] * low[i];
        pieces.add (back.data(), k, out, &weight);
    }
    for (auto i = start; i < y.size(); ++i)
        y[i] = (float) (out[i] / std::max (weight[i], 1.0e-3));
}

double roomOf (const std::vector<float>& x, double rate)
{
    const auto step = (std::size_t) std::lround (rate * 0.005);
    std::vector<float> e;
    for (std::size_t i = 0; i + step <= x.size(); i += step)
        e.push_back ((float) (10.0 * std::log10 (std::inner_product (x.begin() + (std::ptrdiff_t) i, x.begin() + (std::ptrdiff_t) (i + step), x.begin() + (std::ptrdiff_t) i, 0.0) / (double) step + 1.0e-10)));
    return e.size() < 20 ? -70.0 : std::clamp (quantile (e, 0.05) - quantile (e, 0.95), -70.0, -30.0);
}

void hush (const std::vector<float>& performer, std::vector<float>& y, double room)
{
    constexpr int kStep = 220;
    constexpr double kFall = 60.0 * kStep / kRate / 0.35;
    const int n = (int) (std::min (performer.size(), y.size()) / kStep);
    if (n < 20)
        return;
    const auto level = [n] (const std::vector<float>& x) {
        std::vector<float> e ((std::size_t) n);
        for (int t = 0; t < n; ++t)
        {
            double sum = 0.0;
            for (int i = 0; i < kStep; ++i)
                sum += (double) x[(std::size_t) (t * kStep + i)] * x[(std::size_t) (t * kStep + i)];
            e[(std::size_t) t] = (float) (10.0 * std::log10 (sum / kStep + 1.0e-10));
        }
        const auto top = (float) quantile (e, 0.95);
        for (auto& v : e)
            v -= top;
        return e;
    };
    const auto a = level (performer), b = level (y);
    std::vector<double> down ((std::size_t) n), gain ((std::size_t) n);
    std::vector<bool> pause ((std::size_t) n);
    double may = 0.0;
    for (int t = 0; t < n; ++t)
    {
        const double near = *std::max_element (a.begin() + std::max (0, t - 8), a.begin() + std::min (n, t + 9)), allowed = near < -42.0 ? std::max (near + 6.0, room + 3.0) : 0.0;
        may = t == 0 ? allowed : std::max (allowed, may - kFall); // nothing breaks off
        pause[(std::size_t) t] = near < -42.0;
        down[(std::size_t) t] = pause[(std::size_t) t] ? std::clamp (may - b[(std::size_t) t], -40.0, 0.0) : 0.0;
    }
    for (int t = 0; t < n; ++t) // all of a click, not half of it
        gain[(std::size_t) t] = pause[(std::size_t) t] ? std::min (0.0, *std::min_element (down.begin() + std::max (0, t - 4), down.begin() + std::min (n, t + 5))) : 0.0;
    const auto soft = [&] (int t) {
        double sum = 0.0;
        for (int k = -4; k <= 4; ++k)
            sum += (0.5 + 0.5 * std::cos (3.141592653589793 * k / 5.0)) * gain[(std::size_t) std::clamp (t + k, 0, n - 1)];
        return sum / 5.0;
    };
    double here = soft (0), next = soft (std::min (1, n - 1));
    int at = 0;
    for (std::size_t i = 0; i < y.size(); ++i)
    {
        const double p = std::clamp (((double) i - 0.5 * kStep) / kStep, 0.0, n - 1.0);
        if ((int) p != at)
        {
            at = (int) p;
            here = soft (at);
            next = soft (std::min (at + 1, n - 1));
        }
        if (here != 0.0 || next != 0.0)
            y[i] *= (float) std::pow (10.0, (here + (p - at) * (next - here)) / 20.0);
    }
}

Reach reachOf (const std::vector<float>& voice)
{
    const auto b = voicedOf (voice);
    if (b.size() < 20)
        return {};
    // How far the voice reaches is told by its recordings: if it sings there, a little under and half an octave over what it does; if it only speaks, a good
    // octave over it, because people sing higher than they speak.
    const bool sings = held (voice) > 0.46;
    return { std::log2 (quantile (b, 0.05)) - (sings ? 0.25 : 0.1), std::log2 (quantile (b, 0.95)) + (sings ? 0.6 : 1.1) };
}

int octavesFor (const std::vector<float>& performer, const std::vector<float>& voice) { return octavesFor (performer, reachOf (voice)); }

int octavesFor (const std::vector<float>& performer, const Reach& voice, const int* now, std::size_t enough)
{
    const auto a = voicedOf (performer);
    if (a.size() < enough || voice.high <= 0.0)
        return 0;
    int best = 0;
    double least = 1.0e9;
    for (const int k : { 0, -1, 1, -2, 2, -3, 3 })
    {
        const auto out = std::count_if (a.begin(), a.end(), [&] (float f) { const double l = std::log2 ((double) f) + k; return l < voice.low || l > voice.high; });
        const double cost = (double) out / (double) a.size() + 0.15 * std::abs (k) - (now != nullptr && *now == k ? 0.1 : 0.0);
        if (cost < least - 1.0e-12)
        {
            least = cost;
            best = k;
        }
    }
    return best;
}

namespace
{
/** The mean of what is said, which tells more about the person than about the words. */
std::vector<double> meanOf (const std::vector<float>& words)
{
    std::vector<double> mean (kWords, 0.0);
    const std::size_t all = std::max<std::size_t> (1, words.size() / kWords);
    for (std::size_t i = 0; i < words.size() / kWords; ++i)
        for (std::size_t c = 0; c < kWords; ++c)
            mean[c] += words[i * kWords + c] / (double) all;
    return mean;
}

/** Rows from..to without this mean, all of length one. */
std::vector<float> unitOf (const std::vector<float>& words, const std::vector<double>& mean, int from, int to)
{
    std::vector<float> out ((std::size_t) (to - from) * kWords);
    for (int i = from; i < to; ++i)
    {
        const float* x = words.data() + (std::size_t) i * kWords;
        float* y = out.data() + (std::size_t) (i - from) * kWords;
        double sum = 0.0;
        for (std::size_t c = 0; c < kWords; ++c)
        {
            const double v = x[c] - mean[c];
            y[c] = (float) v;
            sum += v * v;
        }
        const auto g = (float) (1.0 / std::sqrt (std::max (sum, 1.0e-20)));
        for (std::size_t c = 0; c < kWords; ++c)
            y[c] *= g;
    }
    return out;
}

float hzAt (const Heard& h, int i) { return 2 * (std::size_t) i < h.hz.size() ? h.hz[2 * (std::size_t) i] : 0.0f; }

/** Looks for the seconds of a voice that a phrase needs. */
class Finder
{
public:
    explicit Finder (const Heard& v) : voice (v)
    {
        const auto raw = loudness (voice.slow);
        rows = std::min ((int) raw.size(), (int) (voice.words.size() / kWords));
        const auto e = smoothed (raw, 2);
        const double top = quantile (e, 0.95);
        for (int at = 0; at < rows;) // pieces of 1.5 to 4 s, cut where it is quietest
        {
            int next = rows;
            if (at + 75 < rows)
                next = (int) (std::min_element (e.begin() + at + 75, e.begin() + std::min (rows, at + 200)) - e.begin());
            const auto loud = std::count_if (e.begin() + at, e.begin() + next, [&] (float x) { return x > top - 30.0; });
            if (next - at > 40 && (double) loud > 0.4 * (next - at))
                parts.emplace_back (at, next);
            at = next;
        }
        units = unitOf (voice.words, meanOf (voice.words), 0, rows);
        // A recording that breaks off in the middle of a word ends where it is quietest in its last second: the network would go on with that word.
        end = rows;
        if (rows > 100 && e[(std::size_t) rows - 1] > top - 30.0)
            end = (int) (std::min_element (e.begin() + rows - 50, e.end()) - e.begin()) + 1;
    }

    /** performance: rows from..to of it, units without its mean. himself: the voice is the performance, and must not be shown what it has to say. */
    [[nodiscard]] std::vector<std::pair<int, int>> find (const Heard& performance, const std::vector<double>& mean, const std::vector<char>& audible, int from, int to, double octaves, int most, bool himself) const
    {
        if (rows <= most && ! himself)
            return { { 0, end } };
        std::vector<std::pair<int, int>> some;
        for (const auto& p : parts)
            if (! himself || p.second <= from || p.first >= to)
                some.push_back (p);
        if (some.empty())
            return { { 0, std::min (rows, most) } };
        // Every audible moment of the performance looks for the nearest tenth of a second of the voice: words by their cosine, pitch by its distance.
        const auto q = unitOf (performance.words, mean, from, to);
        std::vector<int> moments;
        for (int i = from; i < to; i += to - from > 300 ? 2 : 1)
            if (audible[(std::size_t) i] != 0)
                moments.push_back (i);
        std::vector<std::vector<float>> gain (some.size(), std::vector<float> (moments.size(), -9.0f));
        for (std::size_t m = 0; m < moments.size(); ++m)
        {
            const float* x = q.data() + (std::size_t) (moments[m] - from) * kWords;
            const double f = hzAt (performance, moments[m]), lf = std::log2 (std::max (f, 40.0)) + octaves;
            for (std::size_t p = 0; p < some.size(); ++p)
            {
                std::array<float, 5> near;
                near.fill (-9.0f); // the best rows, the worst of them first
                for (int j = some[p].first; j < some[p].second; ++j)
                {
                    const float* y = units.data() + (std::size_t) j * kWords;
                    const double g = hzAt (voice, j);
                    const double away = f > 1.0 && g > 1.0 ? std::min (1.0, std::abs (lf - std::log2 (std::max (g, 40.0)))) : (f > 1.0) != (g > 1.0) ? 0.5 : 0.0;
                    if (const float s = std::inner_product (x, x + kWords, y, 0.0f) - (float) away; s > near[0])
                    {
                        near[0] = s;
                        for (std::size_t i = 0; i + 1 < near.size() && near[i] > near[i + 1]; ++i)
                            std::swap (near[i], near[i + 1]);
                    }
                }
                gain[p][m] = std::accumulate (near.begin(), near.end(), 0.0f) / (float) near.size();
            }
        }
        std::vector<float> have (moments.size(), -2.0f);
        std::vector<std::pair<int, int>> taken;
        for (int left = most;;)
        {
            int best = -1;
            double highest = -1.0;
            for (std::size_t p = 0; p < some.size(); ++p)
            {
                const int length = some[p].second - some[p].first;
                if (length > left || std::find (taken.begin(), taken.end(), some[p]) != taken.end())
                    continue;
                double more = 0.0;
                for (std::size_t m = 0; m < have.size(); ++m)
                    more += std::max (0.0f, gain[p][m] - have[m]);
                if (more / length > highest)
                {
                    highest = more / length;
                    best = (int) p;
                }
            }
            if (best < 0)
                break;
            taken.push_back (some[(std::size_t) best]);
            left -= some[(std::size_t) best].second - some[(std::size_t) best].first;
            for (std::size_t m = 0; m < have.size(); ++m)
                have[m] = std::max (have[m], gain[(std::size_t) best][m]);
        }
        std::sort (taken.begin(), taken.end());
        return taken;
    }

    [[nodiscard]] int length() const noexcept { return rows; }

private:
    const Heard& voice;
    int rows = 0, end = 0;
    std::vector<std::pair<int, int>> parts;
    std::vector<float> units;
};

/** Which rows of 20 ms can be heard. */
std::vector<char> audibleOf (const Heard& h)
{
    const auto e = loudness (h.slow);
    const double least = quantile (e, 0.95) - 35.0;
    std::vector<char> out (h.words.size() / kWords, 0);
    for (std::size_t i = 0; i < std::min (out.size(), e.size()); ++i)
        out[i] = e[i] > least ? 1 : 0;
    return out;
}
} // namespace

std::vector<std::pair<int, int>> exampleFor (const Heard& a, const Heard& b, double octaves, double seconds, bool himself, int from, int to)
{
    const auto rows = (int) (a.words.size() / kWords);
    return Finder (b).find (a, meanOf (a.words), audibleOf (a), std::clamp (from, 0, rows), to < 0 ? rows : std::min (to, rows), octaves, (int) (seconds * 50.0), himself);
}

namespace
{
double melOf (double hz) { return std::log1p (hz / 700.0); }
double colourAt (int b) { return melOf (90.0) + (b + 0.5) * (melOf (17000.0) - melOf (90.0)) / kColours; }
} // namespace

Colours coloursOf (const std::vector<float>& x)
{
    constexpr int kSize = 2048, kStep = 512;
    Colours out {};
    std::vector<float> piece (kSize, 0.0f);
    const int count = x.size() < kSize ? 1 : 1 + (int) ((x.size() - kSize) / kStep);
    std::vector<float> power ((std::size_t) count);
    const auto take = [&] (int t) {
        const std::size_t from = (std::size_t) t * kStep, n = std::min<std::size_t> (kSize, x.size() - std::min (x.size(), from));
        std::fill (piece.begin(), piece.end(), 0.0f);
        std::copy_n (x.begin() + (std::ptrdiff_t) from, n, piece.begin());
    };
    for (int t = 0; t < count; ++t)
    {
        take (t);
        power[(std::size_t) t] = std::inner_product (piece.begin(), piece.end(), piece.begin(), 0.0f) / (float) kSize;
    }
    const double least = quantile (power, 0.95) * std::pow (10.0, -2.5);
    voice::RealFft fft;
    fft.prepare (kSize);
    std::vector<float> re ((std::size_t) fft.numBins()), im (re.size());
    std::vector<double> sum (re.size(), 0.0);
    int loud = 0;
    for (int t = 0; t < count; ++t)
    {
        if (power[(std::size_t) t] <= least)
            continue;
        ++loud;
        take (t);
        for (int i = 0; i < kSize; ++i)
            piece[(std::size_t) i] *= (float) (0.5 - 0.5 * std::cos (6.283185307179586 * i / (kSize - 1)));
        fft.forward (piece.data(), re.data(), im.data());
        for (std::size_t k = 0; k < sum.size(); ++k)
            sum[k] += (double) re[k] * re[k] + (double) im[k] * im[k];
    }
    std::array<int, (std::size_t) kColours> bins {};
    const double low = melOf (90.0), step = (melOf (17000.0) - low) / kColours;
    for (std::size_t k = 0; k < sum.size(); ++k)
        if (const double p = (melOf ((double) k * kRate / kSize) - low) / step; p >= 0.0 && p < kColours)
        {
            out[(std::size_t) p] += sum[k];
            ++bins[(std::size_t) p];
        }
    for (std::size_t b = 0; b < out.size(); ++b)
        out[b] = 10.0 * std::log10 (out[b] / std::max (1, bins[b]) / std::max (1, loud) + 1.0e-12);
    return out;
}

void tone (std::vector<float>& y, const Colours& voice, double share, bool sings)
{
    if (share <= 0.0 || y.size() < 4096)
        return;
    const auto own = coloursOf (y);
    // What lies 55 dB under the loudest band of the voice is no voice.
    const double top = *std::max_element (voice.begin(), voice.end());
    std::array<double, (std::size_t) kColours> weight {}, apart {}, gain {};
    double level = 0.0, sum = 0.0;
    for (std::size_t b = 0; b < own.size(); ++b)
    {
        weight[b] = 1.0 / (1.0 + std::exp (-(voice[b] - top + 55.0) / 3.0));
        if (sings)
            weight[b] /= 1.0 + std::exp (-(colourAt ((int) b) - melOf (1000.0)) / 0.08);
        apart[b] = voice[b] - own[b];
        const double e = std::pow (10.0, own[b] / 10.0);
        level += e * apart[b];
        sum += e;
    }
    static constexpr double kernel[] { 1.0, 2.0, 3.0, 2.0, 1.0 };
    for (int b = 0; b < kColours; ++b)
    {
        double s = 0.0, w = 0.0;
        for (int k = -2; k <= 2; ++k)
        {
            const auto i = (std::size_t) std::clamp (b + k, 0, kColours - 1);
            s += kernel[k + 2] * weight[i] * (apart[i] - level / sum);
            w += kernel[k + 2] * weight[i];
        }
        gain[(std::size_t) b] = std::clamp (share * s / (w + 0.5) * weight[(std::size_t) b], -6.0, 6.0);
    }
    // A filter without a delay of 2047 samples, laid on in pieces.
    constexpr int kSize = 8192, kReach = 1023, kPiece = kSize - 2 * kReach;
    voice::RealFft fft;
    fft.prepare (kSize);
    const auto bins = (std::size_t) fft.numBins();
    std::vector<float> re (bins), im (bins, 0.0f), hr (bins), hi (bins), h (kSize), piece (kSize), out (y.size(), 0.0f);
    for (std::size_t k = 0; k < bins; ++k)
    {
        const double p = (melOf ((double) k * kRate / kSize) - colourAt (0)) / (colourAt (1) - colourAt (0)), q = std::clamp (p, 0.0, kColours - 1.0);
        const auto i = std::min ((std::size_t) q, (std::size_t) kColours - 2);
        re[k] = (float) std::pow (10.0, (gain[i] + (q - (double) i) * (gain[i + 1] - gain[i])) / 20.0);
    }
    fft.inverse (re.data(), im.data(), h.data());
    std::vector<float> filter (kSize, 0.0f);
    for (int i = -kReach; i <= kReach; ++i)
        filter[(std::size_t) ((i + kSize) % kSize)] = (float) (h[(std::size_t) ((i + kSize) % kSize)] * (0.5 + 0.5 * std::cos (3.141592653589793 * i / (kReach + 1))));
    fft.forward (filter.data(), hr.data(), hi.data());
    double before = 0.0, after = 0.0;
    for (std::ptrdiff_t from = 0; from < (std::ptrdiff_t) y.size(); from += kPiece)
    {
        std::fill (piece.begin(), piece.end(), 0.0f);
        for (int i = 0; i < kPiece && from + i < (std::ptrdiff_t) y.size(); ++i)
            piece[(std::size_t) i + (std::size_t) kReach] = y[(std::size_t) (from + i)];
        fft.forward (piece.data(), re.data(), im.data());
        for (std::size_t k = 0; k < bins; ++k)
        {
            const float a = re[k] * hr[k] - im[k] * hi[k], b = re[k] * hi[k] + im[k] * hr[k];
            re[k] = a;
            im[k] = b;
        }
        fft.inverse (re.data(), im.data(), piece.data());
        for (int i = 0; i < kSize; ++i)
            if (const auto at = from + i - kReach; at >= 0 && at < (std::ptrdiff_t) out.size())
                out[(std::size_t) at] += piece[(std::size_t) i];
    }
    for (std::size_t i = 0; i < y.size(); ++i)
    {
        before += (double) y[i] * y[i];
        after += (double) out[i] * out[i];
    }
    const auto g = (float) std::sqrt (before / std::max (after, 1.0e-12));
    for (std::size_t i = 0; i < y.size(); ++i)
        y[i] = g * out[i];
}

void swell (const std::vector<float>& performer, std::vector<float>& y, double share, double seconds, bool whole)
{
    constexpr int kStep = 256, kSize = 2048;
    const auto n = std::min (performer.size(), y.size());
    const auto count = (int) (n / kStep);
    if (count < 8 || (share <= 0.0 && ! whole))
        return;
    // Loudness seen through a window of 46 ms, a value every 256 samples.
    std::vector<double> window (kSize);
    double area = 0.0;
    for (int i = 0; i < kSize; ++i)
        area += window[(std::size_t) i] = 0.5 - 0.5 * std::cos (6.283185307179586 * i / (kSize - 1));
    const auto level = [&] (const std::vector<float>& x) {
        std::vector<float> l ((std::size_t) count);
        for (int t = 0; t < count; ++t)
        {
            double sum = 0.0;
            const std::ptrdiff_t from = (std::ptrdiff_t) t * kStep + kStep / 2 - kSize / 2;
            for (int i = 0; i < kSize; ++i)
                if (const auto at = from + i; at >= 0 && at < (std::ptrdiff_t) n)
                    sum += window[(std::size_t) i] * x[(std::size_t) at] * x[(std::size_t) at];
            l[(std::size_t) t] = (float) (10.0 * std::log10 (sum / area + 1.0e-10));
        }
        return l;
    };
    auto beside = std::async (std::launch::async, level, std::cref (performer));
    const auto b = level (y), a = beside.get();
    const double ta = quantile (a, 0.95), tb = quantile (b, 0.95);
    std::vector<double> w ((std::size_t) count), d ((std::size_t) count);
    double sum = 0.0, weight = 0.0;
    for (std::size_t t = 0; t < w.size(); ++t)
    {
        w[t] = 1.0 / (1.0 + std::exp (-(a[t] - ta + 35.0) / 3.0)) / (1.0 + std::exp (-(b[t] - tb + 35.0) / 3.0));
        d[t] = a[t] - b[t];
        sum += w[t] * d[t];
        weight += w[t];
    }
    if (weight < 1.0e-6)
        return;
    // The slow part of the difference, a Gaussian of so many seconds; never more than 9 dB.
    const double sigma = seconds * kRate / kStep;
    const int reach = (int) (4.0 * sigma) + 1;
    std::vector<double> kernel ((std::size_t) (2 * reach + 1));
    for (int i = -reach; i <= reach; ++i)
        kernel[(std::size_t) (i + reach)] = std::exp (-0.5 * (i / sigma) * (i / sigma));
    const double area2 = std::accumulate (kernel.begin(), kernel.end(), 0.0), mean = whole ? sum / weight : 0.0;
    std::vector<double> gain ((std::size_t) count);
    for (int t = 0; t < count; ++t)
    {
        double s = 0.0, u = 0.0;
        for (int i = std::max (-reach, -t); i <= std::min (reach, count - 1 - t); ++i)
        {
            const double k = kernel[(std::size_t) (i + reach)] / area2;
            s += k * w[(std::size_t) (t + i)] * (d[(std::size_t) (t + i)] - sum / weight);
            u += k * w[(std::size_t) (t + i)];
        }
        gain[(std::size_t) t] = share * std::clamp (s / (u + 0.05), -9.0, 9.0) + mean;
    }
    const auto turn = [&] (std::size_t from, std::size_t to) {
        for (auto i = from; i < to; ++i)
        {
            const double p = std::clamp (((double) i - 0.5 * kStep) / kStep, 0.0, (double) count - 1.0);
            const auto k = std::min ((std::size_t) p, gain.size() - 2);
            y[i] *= (float) std::pow (10.0, (gain[k] + (p - (double) k) * (gain[k + 1] - gain[k])) / 20.0);
        }
    };
    auto half = std::async (std::launch::async, turn, y.size() / 2, y.size());
    turn (0, y.size() / 2);
    half.get();
}

std::vector<std::pair<int, int>> phrasesOf (const std::vector<float>& calm, int rows, int room)
{
    if (calm.empty())
        return { { 0, rows } };
    const auto at = [&] (int row) { return calm[std::min ((std::size_t) (row * kFrame * 50.0), calm.size() - 1)]; };
    // Where there is sound, with a quarter of a second on both sides.
    constexpr int kSilence = 172, kAround = 22;
    const float nothing = (float) quantile (calm, 0.95) - 55.0f;
    std::vector<std::pair<int, int>> islands;
    for (int t = 0; t < rows; ++t)
        if (at (t) > nothing)
        {
            if (islands.empty() || t - islands.back().second > kSilence)
                islands.emplace_back (t, t + 1);
            else
                islands.back().second = t + 1;
        }
    if (islands.empty())
        return { { 0, rows } };
    std::vector<std::pair<int, int>> out;
    for (auto [from, end] : islands)
    {
        from = from <= kSilence ? 0 : from - kAround;
        end = rows - end <= kSilence ? rows : end + kAround;
        for (;;)
        {
            const int left = end - from;
            if (left <= room)
            {
                out.emplace_back (from, end);
                break;
            }
            // Two halves rather than a whole one and a short rest.
            const int last = std::min (from + room - kLap, left < room + 350 ? from + left / 2 + 130 : end), first = last - std::min (room / 3, 260);
            int cut = last;
            float least = 1.0e9f;
            for (int t = first; t <= last; ++t)
                if (const float l = at (t); l < least)
                {
                    least = l;
                    cut = t;
                }
            out.emplace_back (from, cut + kLap);
            from = cut;
        }
    }
    return out;
}

std::vector<int> closestOf (const std::vector<float>& words, const std::vector<std::vector<float>>& made, const std::vector<float>& slow, const std::vector<std::pair<int, int>>& phrases)
{
    const auto e = loudness (slow);
    const float top = e.empty() ? 0.0f : (float) quantile (e, 0.95);
    std::vector<int> out;
    for (const auto& [first, end] : phrases)
    {
        double best = 1.0e9;
        int which = 0;
        for (std::size_t k = 0; k < made.size(); ++k)
        {
            const auto rows = (int) (std::min ({ words.size(), made[k].size(), e.size() * kWords }) / kWords);
            double sum = 0.0;
            int count = 0;
            for (int t = std::max (0, (int) (first * kFrame * 50.0)); t < std::min (rows, (int) std::ceil (end * kFrame * 50.0)); ++t)
            {
                if (e[(std::size_t) t] <= top - 35.0f)
                    continue;
                const float *a = words.data() + (std::size_t) t * kWords, *b = made[k].data() + (std::size_t) t * kWords;
                double ab = 0.0, aa = 1.0e-12, bb = 1.0e-12;
                for (std::size_t i = 0; i < kWords; ++i)
                {
                    ab += (double) a[i] * b[i];
                    aa += (double) a[i] * a[i];
                    bb += (double) b[i] * b[i];
                }
                sum += 1.0 - ab / std::sqrt (aa * bb);
                ++count;
            }
            if (const double d = count > 0 ? sum / count : 0.0; d < best)
            {
                best = d;
                which = (int) k;
            }
        }
        out.push_back (which);
    }
    return out;
}

std::vector<float> joined (const std::vector<std::vector<float>>& sounds, const std::vector<std::pair<int, int>>& phrases, const std::vector<int>& chosen)
{
    auto out = sounds[(std::size_t) chosen[0]];
    for (std::size_t p = 1; p < phrases.size(); ++p)
    {
        const auto& now = sounds[(std::size_t) chosen[p]];
        const auto from = (std::size_t) phrases[p].first * 512, lap = (std::size_t) kLap * 512;
        for (std::size_t i = from; i < out.size(); ++i)
        {
            const double u = i < from + lap ? 0.5 - 0.5 * std::cos (3.141592653589793 * ((double) (i - from) + 0.5) / (double) lap) : 1.0;
            out[i] = (float) ((1.0 - u) * out[i] + u * now[i]);
        }
    }
    return out;
}

namespace
{
#include "Large/Height.inc"
#include "Large/Heal.inc"
} // namespace

Health healthOf (const std::vector<float>& ruined, const std::vector<float>& mended, const std::vector<float>& away, double dB, const std::vector<float>& hiss)
{
    Health out;
    constexpr double kNat = 8.685889638065037; // dB in one natural logarithm of a magnitude
    const int n = (int) (std::min ({ ruined.size(), mended.size(), away.size() }) / (std::size_t) kBands);
    if (n < 8 || dB <= 0.0)
        return out;
    std::vector<float> loud ((std::size_t) n);
    for (int t = 0; t < n; ++t)
        loud[(std::size_t) t] = std::accumulate (mended.begin() + (std::ptrdiff_t) t * kBands, mended.begin() + (std::ptrdiff_t) (t + 1) * kBands, 0.0f) / (float) kBands;
    const double least = quantile (loud, 0.95) - 25.0 / kNat;
    std::array<double, (std::size_t) kBands> colour {};
    std::vector<float> apart;
    for (int b = 0; b < kBands; ++b)
    {
        apart.clear();
        for (int t = 0; t < n; ++t)
            if (loud[(std::size_t) t] > least)
                apart.push_back ((float) (kNat * (ruined[(std::size_t) (t * kBands + b)] - mended[(std::size_t) (t * kBands + b)])));
        const double middle = quantile (apart, 0.5);
        double sum = 0.0, weight = 1.0e-3;
        for (const auto d : apart)
        {
            const double w = std::abs (d - middle) < 12.0 ? 1.0 : 0.02;
            sum += w * d;
            weight += w;
        }
        colour[(std::size_t) b] = sum / weight;
    }
    // Smooth over the bands: a Gaussian of one band, mirrored at the ends.
    for (int b = 0; b < kBands; ++b)
    {
        double sum = 0.0, area = 0.0;
        for (int k = -4; k <= 4; ++k)
        {
            const int c = b + k < 0 ? -(b + k) - 1 : b + k >= kBands ? 2 * kBands - 1 - (b + k) : b + k;
            const double w = std::exp (-0.5 * k * k);
            sum += w * colour[(std::size_t) c];
            area += w;
        }
        // The mended voice does not know the colour well, 6 dB wrong where the recording is healthy: what is under 4 dB is not believed, of the rest 4 dB less.
        const double found = sum / area;
        out.colour[(std::size_t) b] = (float) (found > 0.0 ? std::max (0.0, found - 4.0) : std::min (0.0, found + 4.0));
    }
    out.stays.resize ((std::size_t) (n * kBands));
    for (int t = 0; t < n; ++t)
    {
        const double half = dB * ((std::size_t) t < hiss.size() ? std::pow (2.8, (double) hiss[(std::size_t) t]) : 1.0);
        for (int b = 0; b < kBands; ++b)
        {
            const double s = away[(std::size_t) (t * kBands + b)] / half;
            out.stays[(std::size_t) (t * kBands + b)] = (float) (1.0 / (1.0 + s * s * s * s));
        }
    }
    return out;
}

void splice (const std::vector<float>& ruined, std::vector<float>& made, const Health& health)
{
    constexpr int kSize = 2048, kStep = 512, kBins = kSize / 2 + 1; // a piece around the middle of every row
    const int rows = (int) (health.stays.size() / (std::size_t) kBands);
    if (rows < 1)
        return;
    // Every bin lies between the middles of two bands.
    const auto& middles = middlesForSound();
    std::array<int, (std::size_t) kBins> under {};
    std::array<float, (std::size_t) kBins> over {}, tint {};
    for (int k = 0; k < kBins; ++k)
    {
        const double f = k * kRate / kSize;
        int b = 0;
        while (b < kBands - 2 && middles[(std::size_t) b + 1] <= f)
            ++b;
        under[(std::size_t) k] = b;
        over[(std::size_t) k] = (float) std::clamp ((f - middles[(std::size_t) b]) / (middles[(std::size_t) b + 1] - middles[(std::size_t) b]), 0.0, 1.0);
        tint[(std::size_t) k] = (float) std::pow (10.0, -(health.colour[(std::size_t) b] + over[(std::size_t) k] * (health.colour[(std::size_t) b + 1] - health.colour[(std::size_t) b])) / 20.0);
    }
    std::array<float, (std::size_t) kSize> window {}, piece {};
    for (int i = 0; i < kSize; ++i)
        window[(std::size_t) i] = (float) std::sin (3.141592653589793 * i / kSize);
    voice::RealFft fft;
    fft.prepare (kSize);
    std::array<float, (std::size_t) kBins> ar {}, ai {}, br {}, bi {};
    const auto spectrum = [&] (const std::vector<float>& x, std::ptrdiff_t first, float* re, float* im) {
        for (int i = 0; i < kSize; ++i)
            piece[(std::size_t) i] = first + i >= 0 && first + i < (std::ptrdiff_t) x.size() ? x[(std::size_t) (first + i)] * window[(std::size_t) i] : 0.0f;
        fft.forward (piece.data(), re, im);
    };
    std::vector<double> out (made.size(), 0.0), weight (made.size(), 0.0);
    for (int t = -2; t < (int) (made.size() / kStep) + 3; ++t)
    {
        const auto first = (std::ptrdiff_t) t * kStep + kStep / 2 - kSize / 2;
        const float* stays = health.stays.data() + (std::ptrdiff_t) std::clamp (t, 0, rows - 1) * kBands;
        spectrum (ruined, first, ar.data(), ai.data());
        spectrum (made, first, br.data(), bi.data());
        for (std::size_t k = 0; k < (std::size_t) kBins; ++k)
        {
            const float w = stays[under[k]] + over[k] * (stays[under[k] + 1] - stays[under[k]]), old = w * tint[k];
            br[k] = old * ar[k] + (1.0f - w) * br[k];
            bi[k] = old * ai[k] + (1.0f - w) * bi[k];
        }
        fft.inverse (br.data(), bi.data(), piece.data());
        for (int i = 0; i < kSize; ++i)
            if (const auto to = first + i; to >= 0 && to < (std::ptrdiff_t) made.size())
            {
                out[(std::size_t) to] += (double) piece[(std::size_t) i] * window[(std::size_t) i];
                weight[(std::size_t) to] += (double) window[(std::size_t) i] * window[(std::size_t) i];
            }
    }
    for (std::size_t i = 0; i < made.size(); ++i)
        made[i] = (float) (out[i] / std::max (weight[i], 1.0e-3));
}

bool illnessOf (LargeNets& nets, const MelRows& look, std::vector<float>& away, std::string& error)
{
    constexpr int kMost = 5168, kAround = 172; // rows at once, a minute, and what is heard before and after them
    away.assign (look.rows.size(), 0.0f);
    for (int at = 0; at < look.frames; at += kMost)
    {
        const int from = std::max (0, at - kAround), end = std::min (look.frames, at + kMost + kAround), n = end - from;
        const auto net = nets.open ("doctor", { { "frames", n } }, error);
        if (net == nullptr)
            return false;
        std::vector<Array> y;
        if (! net->run ({ { { 1, n, kBands }, std::vector<float> (look.rows.begin() + (std::ptrdiff_t) from * kBands, look.rows.begin() + (std::ptrdiff_t) end * kBands) } }, y, error))
            return false;
        if (y.empty() || y[0].data.size() != (std::size_t) n * kBands)
            return error = "The network answers in another shape.", false;
        const int last = std::min (look.frames, at + kMost);
        std::copy (y[0].data.begin() + (std::ptrdiff_t) (at - from) * kBands, y[0].data.begin() + (std::ptrdiff_t) (last - from) * kBands, away.begin() + (std::ptrdiff_t) at * kBands);
    }
    return true;
}

std::array<float, 192> healedOf (const std::array<float, 192>& who)
{
    std::array<double, kHealRank> few {};
    for (std::size_t i = 0; i < who.size(); ++i)
        for (std::size_t k = 0; k < kHealRank; ++k)
            few[k] += (double) who[i] * kHealA[i * kHealRank + k];
    std::array<float, 192> out {};
    for (std::size_t i = 0; i < out.size(); ++i)
    {
        double v = kHealC[i];
        for (std::size_t k = 0; k < kHealRank; ++k)
            v += few[k] * kHealB[k * out.size() + i];
        out[i] = (float) v * kHealSize;
    }
    return out;
}

double aboveUsual (const std::array<float, 192>& who, const std::vector<float>& hz)
{
    const auto v = voicedOf (hz);
    if (v.size() < 20)
        return 0.0;
    double usual = kUsualAt;
    for (std::size_t i = 0; i < who.size(); ++i)
        usual += (double) kUsual[i] * who[i];
    const double rise = std::max (0.0, 12.0 * (std::log2 ((double) quantile (v, 0.5)) - usual));
    return rise * rise / (rise + kSure) / 12.0; // a small rise is believed by half, a large one nearly whole
}

Heard cutOut (const Heard& all, const std::vector<std::pair<int, int>>& pieces, int rows)
{
    Heard e;
    for (const auto& [from, to] : pieces)
    {
        e.words.insert (e.words.end(), all.words.begin() + (std::ptrdiff_t) ((std::size_t) from * kWords), all.words.begin() + (std::ptrdiff_t) ((std::size_t) to * kWords));
        for (std::size_t i = 2 * (std::size_t) from; i < 2 * (std::size_t) to; ++i)
            e.hz.push_back (i < all.hz.size() ? all.hz[i] : 0.0f);
        for (int t = (int) std::ceil (from * 0.02 / kFrame - 0.5); (t + 0.5) * kFrame < to * 0.02 && t < all.look.frames && e.look.frames < rows; ++t, ++e.look.frames)
        {
            e.look.rows.insert (e.look.rows.end(), all.look.rows.begin() + (std::ptrdiff_t) t * kBands, all.look.rows.begin() + (std::ptrdiff_t) (t + 1) * kBands);
            e.seen.insert (e.seen.end(), all.seen.begin() + (std::ptrdiff_t) t * kMouth, all.seen.begin() + (std::ptrdiff_t) (t + 1) * kMouth);
        }
    }
    return e;
}

bool convertNaturally (LargeNets& nets, const NaturalVoice& voice, const std::vector<float>& performance, const NaturalSettings& s, std::vector<float>& out, const Progress& progress, std::string& error)
{
    auto x44 = performance;
    const double was = evenOut (x44);
    const auto going = [&] (double from, double to) { return [&progress, from, to] (double p) { return progress == nullptr || progress (from + (to - from) * p); }; };
    Heard a;
    if (x44.size() < 4096 || ! hear (nets, x44, a, going (0.0, 0.2), error, s.himself, s.script))
        return error = error.empty() ? "The recording is too short." : error, false;
    nets.forget();
    auto b = voice.heard;
    const auto sung = bridgedOf (sungOf (a.hz, a.sure), a.slow);
    const bool song = s.key == NaturalSettings::Key::Song || (s.key == NaturalSettings::Key::Auto && held (sung) > 0.46);
    if (s.strict && song && ! s.himself) // the twin that mends has learnt from pitches as they are heard, uncertain ones too
    {
        a.hz = sung;
        b.hz = bridgedOf (sungOf (b.hz, b.sure), b.slow);
    }
    // How far each row goes towards the voice: where the performer has a pitch, not in his pauses, breaths and consonants.
    std::vector<float> lean = consonantsOf (x44, a.look.frames);
    for (int t = 0; t < (int) lean.size(); ++t)
    {
        double pitched = 0.0;
        for (int k = -2; k <= 2; ++k)
        {
            const auto i = (std::size_t) std::max (0.0, (std::clamp (t + k, 0, (int) lean.size() - 1) + 0.5) * kFrame * 100.0);
            pitched += sung.empty() ? 0.0 : sung[std::min (i, sung.size() - 1)] > 0.0f ? 0.2 : 0.0;
        }
        const double c = lean[(std::size_t) t];
        lean[(std::size_t) t] = (float) (s.likeness * s.most * pitched * (1.0 - c) - (song ? s.spare * c : 0.0));
    }
    lean = glided (lean, s.glide);
    double octaves = s.semitones / 12.0;
    if (s.key == NaturalSettings::Key::Kept)
        ;
    else if (song)
        octaves += octavesFor (a.hz, b.hz);
    else if (const auto f = voicedOf (a.hz), g = voicedOf (b.hz); f.size() > 5 && g.size() > 5)
    {
        octaves += std::log2 (quantile (g, 0.5) / quantile (f, 0.5));
        if (std::array<float, 192> his {}; s.height > 0.0)
        {
            if (! nets.who (a.slow, his, nullptr, error))
                return false;
            octaves += s.height * (aboveUsual (his, a.hz) - aboveUsual (voice.who, b.hz));
        }
    }

    const double push = song && ! s.himself ? s.sung : s.push;
    const bool twin = s.himself && nets.has ("restorer") && nets.has ("restorer_guide");
    const auto speaks = twin ? healedOf (voice.who) : voice.who; // a telephone, a room and a codec change the numbers that say who he is
    // Phrases that fit beside twenty seconds of the voice, cut where the performer is quietest.
    const Finder finder (b);
    const int most = (int) (kKept * 50.0), beside = (int) std::ceil (std::min (finder.length(), most) * 0.02 / kFrame) + 1, frames = a.look.frames, room = kWindow - beside;
    if (finder.length() < 12 || frames < 4)
        return error = "The recording is too short.", false;
    const auto phrases = phrasesOf (smoothed (loudness (a.slow), 2), frames, room);

    // For every phrase the seconds of the voice that it needs, put together from pieces; and the guide reads words and pitch of both.
    struct Shown
    {
        std::vector<float> look, known, told, seen; // rows of the spectrogram; what the guide says about them, and about the phrase; what the window shows of them
        int rows = 0, from = 0, end = 0; // rows of the voice; what is made of the performance: the phrase, and what stands around it
    };
    std::vector<Shown> shown (phrases.size());
    {
        const auto guide = nets.open (twin ? "restorer_guide" : "guide", {}, error);
        if (guide == nullptr)
            return false;
        const auto ask = [&] (Told told, std::vector<float>& answer) {
            const auto rows = (std::int64_t) told.notes.size();
            std::vector<Array> y;
            if (! guide->run ({ { { 1, rows, (std::int64_t) kWords }, std::move (told.words) }, { { 1, rows }, std::move (told.notes) } }, y, error))
                return false;
            if (y.empty() || y[0].data.size() != (std::size_t) rows * kWords)
                return error = "The guide answers in another shape.", false;
            answer = std::move (y[0].data);
            return true;
        };
        const auto mean = meanOf (a.words);
        const auto audible = audibleOf (a);
        for (std::size_t p = 0; p < phrases.size(); ++p)
        {
            const auto row = [&] (int frame) { return std::clamp ((int) (frame * kFrame * 50.0), 0, (int) audible.size()); };
            auto e = cutOut (b, finder.find (a, mean, audible, row (phrases[p].first), row (phrases[p].second), octaves, most, s.himself), beside);
            auto& it = shown[p];
            it.seen = std::move (e.seen);
            it.rows = e.look.frames;
            if (! ask ({ e, 0, it.rows, s.after, 0.0 }, it.known))
                return false;
            it.look = std::move (e.look.rows);
            if (! going (0.2, 0.25) ((double) (p + 1) / (double) phrases.size()))
                return error = "Stopped.", false;
        }
        // All of them become as long as the longest, by what stands around them: a card plans the network anew for every length, and that costs as much as five steps.
        int all = 0;
        for (std::size_t p = 0; p < phrases.size(); ++p)
            all = std::max (all, shown[p].rows + phrases[p].second - phrases[p].first);
        for (std::size_t p = 0; p < phrases.size(); ++p)
        {
            auto& to = shown[p];
            const int n = all - to.rows, spare = n - (phrases[p].second - phrases[p].first);
            to.end = std::min (frames, std::max (0, phrases[p].first - spare / 2) + n);
            to.from = std::max (0, to.end - n);
            if (! ask ({ a, to.from, to.end - to.from, s.after, octaves }, to.told))
                return false;
        }
    }

    // From noise to the spectrogram.
    const int attempts = std::clamp (s.attempts, 1, 8);
    MelRows look; // all attempts, one after the other, silence between them
    look.bands = kBands;
    look.frames = attempts * (frames + kApart) - kApart;
    look.rows.assign ((std::size_t) look.frames * (std::size_t) kBands, std::log (1.0e-5f));
    std::vector<double> times { 0.0, 0.0048, 0.0192, 0.0431, 0.0761 };
    for (int i = 0; i <= std::max (1, s.late); ++i)
        times.push_back (0.11 + 0.89 * i / std::max (1, s.late));
    times.erase (std::remove_if (times.begin(), times.end(), [&] (double t) { return t < std::min (0.9, s.keep); }), times.end());
    struct Chance
    {
        std::mt19937 rng;
        std::normal_distribution<float> normal {};
    };
    std::vector<Chance> chances;
    for (int k = 0; k < attempts; ++k)
        chances.push_back ({ std::mt19937 (s.seed + 100u * (unsigned) k) });
    std::unique_ptr<Network> net;
    std::int64_t size = 0;
    for (std::size_t p = 0; p < phrases.size(); ++p)
    {
        const int from = shown[p].from, n = shown[p].end - from, m = shown[p].rows;
        const std::int64_t all = m + n;
        if (net == nullptr || size != all)
        {
            net.reset(); // two of them would not fit on a small card
            if ((net = nets.open (twin ? "restorer" : "walker", { { "frames", all } }, error)) == nullptr)
                return false;
            size = all;
        }
        std::vector<float> x ((std::size_t) (all * kBands), 0.0f);
        // Three questions: with everything; with nothing; with the words, but without the voice.
        std::vector<float> told = std::move (shown[p].known);
        told.insert (told.end(), shown[p].told.begin(), shown[p].told.end());
        std::vector<float> example = std::move (shown[p].look);
        example.resize ((std::size_t) (all * kBands), 0.0f);
        const std::vector<float> none ((std::size_t) (all * kBands), 0.0f), silent (told.size(), 0.0f), nobody (192, 0.0f), who (speaks.begin(), speaks.end());
        const std::vector<std::int64_t> wide { 1, all, kBands }, deep { 1, all, (std::int64_t) kWords };
        std::array<std::vector<Array>, 3> given { std::vector<Array> { { wide, x }, { wide, example }, { deep, told }, { { 1, 192 }, who }, { { 1 }, { 0.0f } } },
                                                  std::vector<Array> { { wide, x }, { wide, none }, { deep, silent }, { { 1, 192 }, nobody }, { { 1 }, { 0.0f } } },
                                                  std::vector<Array> { { wide, x }, { wide, none }, { deep, told }, { { 1, 192 }, nobody }, { { 1 }, { 0.0f } } } };
        std::vector<float> seen;
        const auto numbers = (int) net->width ("seen"); // of a row of the window: the mouth, or for the twin the bad recording itself
        if (numbers > 0)
        {
            // Of the voice its own rows, of the phrase the performer's; the twin sees nothing beside the example, which is as bad.
            if (numbers != (twin ? kBands : kMouth))
                return error = "The window of this network shows something else.", false;
            seen.resize ((std::size_t) (all * numbers), 0.0f);
            if (twin)
                std::transform (a.look.rows.begin() + (std::ptrdiff_t) from * kBands, a.look.rows.begin() + (std::ptrdiff_t) (from + n) * kBands, seen.begin() + (std::ptrdiff_t) m * kBands, [] (float v) { return (v + 5.0f) / 3.0f; });
            else
            {
                std::copy (shown[p].seen.begin(), shown[p].seen.end(), seen.begin());
                std::copy (a.seen.begin() + (std::ptrdiff_t) from * kMouth, a.seen.begin() + (std::ptrdiff_t) (from + n) * kMouth, seen.begin() + (std::ptrdiff_t) m * kMouth);
            }
            for (auto& v : seen)
                v *= (float) s.window;
            const std::vector<std::int64_t> shape { 1, all, numbers };
            for (auto& g : given) // the question that is told nothing else sees it too, as in the lessons: the push does not push what is seen
                g.push_back ({ shape, seen });
        }
        for (int k = 0; k < attempts; ++k)
        {
            for (std::size_t i = 0; i < (std::size_t) (n * kBands); ++i)
                x[(std::size_t) (m * kBands) + i] = s.noise != nullptr ? (*s.noise)[(std::size_t) (from * kBands) + i] : chances[(std::size_t) k].normal (chances[(std::size_t) k].rng);
            if (const double t = times[0]; t > 0.0)
                for (std::size_t i = 0; i < (std::size_t) (n * kBands); ++i)
                {
                    auto& v = x[(std::size_t) (m * kBands) + i];
                    v = (float) ((1.0 - t) * v + t * a.look.rows[(std::size_t) (from * kBands) + i]);
                }
            for (std::size_t i = 0; i + 1 < times.size(); ++i)
            {
                const double t = times[i], step = times[i + 1] - t;
                const bool pushing = t < s.until, leaning = s.likeness > 0.0 && t <= 0.33 && pushing;
                std::vector<double> way ((std::size_t) (n * kBands), 0.0);
                for (std::size_t q = 0; q < given.size(); ++q)
                {
                    if ((q == 1 && ! pushing) || (q == 2 && ! leaning))
                        continue;
                    std::copy (x.begin() + (std::ptrdiff_t) m * kBands, x.end(), given[q][0].data.begin() + (std::ptrdiff_t) m * kBands);
                    if (given[q].size() > 5 && t <= s.shut)
                        given[q][5].data = seen;
                    else if (given[q].size() > 5)
                        std::fill (given[q][5].data.begin(), given[q][5].data.end(), 0.0f);
                    given[q][4].data[0] = (float) t;
                    std::vector<Array> answer;
                    if (! net->run (given[q], answer, error))
                        return false;
                    if (answer.empty() || answer[0].data.size() != x.size())
                        return error = "The network answers in another shape.", false;
                    for (int r = 0; r < n; ++r)
                    {
                        const double l = leaning ? lean[(std::size_t) (from + r)] : 0.0, share = q == 0 ? 1.0 + (pushing ? push : 0.0) + l : q == 1 ? -push : -l;
                        for (int c = 0; c < kBands; ++c)
                            way[(std::size_t) (r * kBands + c)] += share * answer[0].data[(std::size_t) ((m + r) * kBands + c)];
                    }
                }
                for (std::size_t j = 0; j < way.size(); ++j)
                    x[(std::size_t) (m * kBands) + j] += (float) (step * way[j]);
                if (! going (0.25, 0.85) (((double) p + ((double) k + (double) (i + 1) / (double) (times.size() - 1)) / attempts) / (double) phrases.size()))
                    return error = "Stopped.", false;
            }
            for (int r = phrases[p].first - from; r < phrases[p].second - from; ++r)
            {
                const int into = from + r - phrases[p].first;
                const double u = p > 0 && into < kLap ? 0.5 - 0.5 * std::cos (3.141592653589793 * (into + 0.5) / kLap) : 1.0;
                for (int c = 0; c < kBands; ++c)
                {
                    auto& to = look.rows[((std::size_t) k * (std::size_t) (frames + kApart) + (std::size_t) (from + r)) * (std::size_t) kBands + (std::size_t) c];
                    const float v = x[(std::size_t) ((m + r) * kBands + c)];
                    if (! std::isfinite (v))
                        return error = "The network has lost its way on this device.", false;
                    to = (float) (u * v + (1.0 - u) * to);
                }
            }
        }
    }
    net.reset();
    std::vector<float> away; // of a recording that is mended: how ruined every place is
    if (twin && s.trust > 0.0 && nets.has ("doctor") && ! illnessOf (nets, a.look, away, error))
        return false;
    const auto hiss = away.empty() ? std::vector<float> {} : consonantsOf (x44, frames);
    std::vector<Health> healthy;
    for (int k = 0; ! away.empty() && k < attempts; ++k)
    {
        const auto first = look.rows.begin() + (std::ptrdiff_t) k * (frames + kApart) * kBands;
        healthy.push_back (healthOf (a.look.rows, std::vector<float> (first, first + (std::ptrdiff_t) frames * kBands), away, s.trust, hiss));
    }
    if (! nets.sound (look, out, going (0.85, attempts > 1 ? 0.95 : 1.0), error))
        return false;
    for (std::size_t k = 0; k < healthy.size(); ++k)
    {
        const auto first = std::min ((std::size_t) k * (std::size_t) (frames + kApart) * 512, out.size()), end = std::min (first + (std::size_t) frames * 512, out.size());
        std::vector<float> one (out.begin() + (std::ptrdiff_t) first, out.begin() + (std::ptrdiff_t) end);
        splice (x44, one, healthy[k]);
        std::copy (one.begin(), one.end(), out.begin() + (std::ptrdiff_t) first);
    }
    if (attempts > 1)
    {
        std::vector<std::vector<float>> sounds, said ((std::size_t) attempts);
        for (int k = 0; k < attempts; ++k)
        {
            const auto first = out.begin() + (std::ptrdiff_t) k * (frames + kApart) * 512;
            sounds.emplace_back (first, first + (std::ptrdiff_t) frames * 512);
            if (! nets.words (resample (sounds.back(), kRate, 16000.0, true), said[(std::size_t) k], going (0.95 + 0.05 * k / attempts, 0.95 + 0.05 * (k + 1) / attempts), error, s.himself))
                return false;
        }
        nets.forget();
        out = joined (sounds, phrases, closestOf (a.words, said, a.slow, phrases));
    }
    out.resize (x44.size(), 0.0f);
    tone (out, voice.colours, s.tone, song);
    breathe (x44, out, s.breath, s.seed);
    swell (x44, out, s.dynamics, song ? 0.025 : 0.08); // a vibrato is a pulse of loudness too
    if (s.dynamics > 0.0)
    {
        hush (x44, out, (double) voice.room[0]);
        clicks (x44, out);
    }
    // As loud as the performance was.
    if (auto y = out; was > -75.0)
        if (const double is = evenOut (y); is > -75.0)
            for (auto& v : out)
                v *= (float) std::pow (10.0, (was - is) / 20.0);
    return true;
}
} // namespace zygote::large
