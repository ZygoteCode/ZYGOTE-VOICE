#include "Large/Rvc/RvcEars.h"

#include <algorithm>
#include <cmath>
#include <future>
#include <limits>
#include <numeric>

namespace zygote::large
{
namespace
{
constexpr int kHop = 160, kBins = 360, kMoment = 1024;

/** The mean of nine steps around the most likely one, in hertz; 0 where even that is not likely. first, step: of the scale, in cents over 10 Hz. */
double hertzOf (const float* p, double first, double step, float least, bool pressed)
{
    const int top = (int) (std::max_element (p, p + kBins) - p);
    if (! (p[top] > least))
        return 0.0;
    double sum = 0.0, weight = 0.0;
    for (int k = top - 4; k <= top + 4; ++k)
    {
        if (! pressed && (k < 0 || k >= kBins))
            continue;
        const int j = std::clamp (k, 0, kBins - 1); // FCPE counts the last step again and again at the ends of its scale
        sum += p[j] * (first + step * j);
        weight += p[j];
    }
    return 10.0 * std::exp2 (sum / weight / 1200.0);
}
double fromRmvpe (const float* p) { return hertzOf (p, 1997.3794084376191, 20.0, 0.03f, false); }
double fromFcpe (const float* p)
{
    static const double low = 1200.0 * std::log2 (3.27), high = 1200.0 * std::log2 (197.55);
    return hertzOf (p, low, (high - low) / (kBins - 1), 0.006f, true);
}

/** Moments of 64 ms every 10 ms, centred, each without its mean and divided by its spread. */
void momentsOf (const std::vector<float>& x, int first, int count, float* to)
{
    const auto n = (std::ptrdiff_t) x.size();
    for (int t = 0; t < count; ++t)
    {
        float* m = to + (std::ptrdiff_t) t * kMoment;
        double mean = 0.0, spread = 0.0;
        for (std::ptrdiff_t i = 0; i < kMoment; ++i)
        {
            const auto at = (std::ptrdiff_t) (first + t) * kHop - kMoment / 2 + i;
            m[i] = at >= 0 && at < n ? x[(std::size_t) at] : 0.0f;
            mean += m[i];
        }
        mean /= kMoment;
        for (int i = 0; i < kMoment; ++i)
            spread += (m[i] - mean) * (m[i] - mean);
        spread = std::max (std::sqrt (spread / (kMoment - 1)), 1.0e-10);
        for (int i = 0; i < kMoment; ++i)
            m[i] = (float) ((m[i] - mean) / spread);
    }
}

bool answersIn (const std::vector<Array>& y, std::size_t wanted, const char* who, std::string& error)
{
    if (! y.empty() && y[0].data.size() >= wanted)
        return true;
    error = std::string (who) + " answers in another shape.";
    return false;
}

/** The whole of a recording in windows of ten seconds; one second on both sides is only there to be heard. hear: a window -> a value for every frame of it and one more. */
template <typename Hear>
bool inWindows (const std::vector<float>& x, std::vector<double>& hz, const Progress& progress, std::string& error, Hear&& hear)
{
    constexpr int kWindow = 1000, kAround = 100;
    const int count = (int) (x.size() / kHop) + 1;
    hz.assign ((std::size_t) count, 0.0);
    if (x.size() <= (std::size_t) kWindow * kHop)
    {
        if (! hear (x, hz, error))
            return false;
        hz.resize ((std::size_t) count, 0.0);
        return ! progress || progress (1.0) || (error = "Stopped.", false);
    }
    for (int start = 0; start < count - 1; start += kWindow)
    {
        int end = std::min (start + kWindow, count - 1);
        if (end == count - 1)
            end = count;
        const int left = std::max (0, start - kAround);
        const auto right = std::min (x.size(), (std::size_t) (end + kAround) * kHop);
        const std::vector<float> piece (x.begin() + (std::ptrdiff_t) left * kHop, x.begin() + (std::ptrdiff_t) right);
        std::vector<double> some;
        if (! hear (piece, some, error))
            return false;
        for (int t = start; t < end; ++t)
            if (const auto k = (std::size_t) (t - left); k < some.size())
                hz[(std::size_t) t] = some[k];
        if (progress && ! progress ((double) end / count))
        {
            error = "Stopped.";
            return false;
        }
    }
    return true;
}

bool swiftOn (Network& net, const std::vector<float>& x, int frames, std::vector<double>& hz, std::string& error)
{
    // As many windows of 16 ms as fit; long recordings in pieces of half a minute that know a little of what is around them.
    constexpr int kStep = 256, kPiece = 1875, kLeft = 11, kRight = 10;
    const int n = std::max (1, (int) x.size() / kStep);
    std::vector<float> pitch, sure;
    for (int start = 0; start < n; start += kPiece)
    {
        const int end = std::min (start + kPiece, n), left = std::max (0, start - kLeft);
        const auto to = end < n ? std::min (x.size(), (std::size_t) (end + kRight) * kStep) : x.size();
        std::vector<Array> in { { { 1, (std::int64_t) to - left * kStep }, { x.begin() + (std::ptrdiff_t) left * kStep, x.begin() + (std::ptrdiff_t) to } }, { {}, { 50.0f } }, { {}, { 1100.0f } } }, y;
        if (! net.run (in, y, error))
            return false;
        if (y.size() < 2 || y[0].data.size() < (std::size_t) (end - left) || y[1].data.size() != y[0].data.size())
        {
            error = "SwiftF0 answers in another shape.";
            return false;
        }
        for (int t = start; t < end; ++t)
        {
            const auto k = (std::size_t) (t - left);
            const float* w = in[0].data.data() + k * kStep;
            const float loud = std::abs (*std::max_element (w, w + std::min<std::size_t> (kStep, in[0].data.size() - k * kStep), [] (float a, float b) { return std::abs (a) < std::abs (b); }));
            pitch.push_back (y[0].data[k]);
            sure.push_back (loud < 1.0e-3f ? 0.0f : y[1].data[k]);
        }
    }
    hz = overFrames (pitch, sure, frames);
    return true;
}
} // namespace

const char* fileOf (PitchEar ear) noexcept
{
    static constexpr const char* names[] { "rmvpe", "fcpe", "crepe", "swiftf0" };
    return names[(std::size_t) ear];
}

std::vector<double> wayThrough (const std::vector<float>& likely, int frames)
{
    // The scale of CREPE has steps of 20 cents from 31.7 Hz on; only 50 to 1100 Hz are looked at.
    static const auto binOf = [] (double hz, bool up) { const double b = (1200.0 * std::log2 (hz / 10.0) - 1997.3794084376191) / 20.0; return (int) (up ? std::ceil (b) : std::floor (b)); };
    static const int low = binOf (50.0, false), high = binOf (1100.0, true);
    constexpr int kJump = 12;
    std::vector<double> out ((std::size_t) std::max (0, frames), 0.0), sure = out;
    if (frames <= 0 || likely.size() < (std::size_t) frames * kBins)
        return out;
    // Viterbi in logarithms: the likelihoods through a softmax, and steps that become less likely the wider they are.
    static const auto step = [] {
        std::vector<double> t ((std::size_t) (kBins * kBins), -std::numeric_limits<double>::infinity());
        for (int a = 0; a < kBins; ++a)
        {
            double sum = 0.0;
            for (int b = 0; b < kBins; ++b)
                sum += std::max (kJump - std::abs (a - b), 0);
            for (int b = std::max (0, a - kJump + 1); b < std::min (kBins, a + kJump); ++b)
                t[(std::size_t) (a * kBins + b)] = std::log ((kJump - std::abs (a - b)) / sum);
        }
        return t;
    }();
    std::vector<double> best ((std::size_t) kBins), next ((std::size_t) kBins);
    std::vector<std::int16_t> from ((std::size_t) frames * kBins, 0);
    for (int t = 0; t < frames; ++t)
    {
        const float* p = likely.data() + (std::ptrdiff_t) t * kBins;
        double sum = 0.0;
        for (int b = low; b < high; ++b)
            sum += std::exp ((double) p[b]);
        const double whole = std::log (sum);
        for (int b = 0; b < kBins; ++b)
        {
            const double here = b >= low && b < high ? p[b] - whole : -1.0e9;
            double top = -std::numeric_limits<double>::infinity();
            int who = b;
            if (t == 0)
                top = -std::log ((double) kBins);
            else
                for (int a = std::max (0, b - kJump + 1); a < std::min (kBins, b + kJump); ++a)
                    if (const double v = best[(std::size_t) a] + step[(std::size_t) (a * kBins + b)]; v > top)
                    {
                        top = v;
                        who = a;
                    }
            next[(std::size_t) b] = top + here;
            from[(std::size_t) t * kBins + (std::size_t) b] = (std::int16_t) who;
        }
        best.swap (next);
    }
    int at = (int) (std::max_element (best.begin(), best.end()) - best.begin());
    for (int t = frames - 1; t >= 0; --t)
    {
        const float* p = likely.data() + (std::ptrdiff_t) t * kBins;
        double cents = 0.0, weight = 0.0;
        for (int k = std::max (low, at - 4); k <= std::min (high - 1, at + 4); ++k)
        {
            cents += p[k] * (20.0 * k + 1997.3794084376191);
            weight += p[k];
        }
        out[(std::size_t) t] = 10.0 * std::exp2 ((weight > 1.0e-9 ? cents / weight : 20.0 * at + 1997.3794084376191) / 1200.0);
        sure[(std::size_t) t] = p[at];
        at = from[(std::size_t) t * kBins + (std::size_t) at];
    }
    // The middle of three certainties decides, the mean of three pitches counts.
    std::vector<double> hz ((std::size_t) frames, 0.0);
    for (int t = 0; t < frames; ++t)
    {
        const auto mirrored = [frames] (int i) { return (std::size_t) (frames == 1 ? 0 : i < 0 ? -i : i >= frames ? 2 * frames - 2 - i : i); };
        std::array<double, 3> s { sure[mirrored (t - 1)], sure[(std::size_t) t], sure[mirrored (t + 1)] };
        if (t == 0 || t == frames - 1) // the mirrored neighbour does not count at the ends: the smaller one of two
            s = { t == 0 ? sure[(std::size_t) t] : sure[mirrored (t - 1)], t == 0 ? sure[mirrored (t + 1)] : sure[(std::size_t) t], std::numeric_limits<double>::infinity() };
        std::sort (s.begin(), s.end());
        if (s[t == 0 || t == frames - 1 ? 0 : 1] < 0.1)
            continue;
        double sum = 0.0;
        int count = 0;
        for (int k = std::max (0, t - 1); k <= std::min (frames - 1, t + 1); ++k, ++count)
            sum += out[(std::size_t) k];
        hz[(std::size_t) t] = sum / count;
    }
    return hz;
}

std::vector<double> overFrames (const std::vector<float>& given, const std::vector<float>& certain, int frames, double low, double high)
{
    constexpr double kFrame = 256.0 / 16000.0, kLeast = 0.5;
    std::vector<double> pitch (given.begin(), given.end()), sure (certain.begin(), certain.end()), hz ((std::size_t) std::max (0, frames), 0.0);
    const auto n = std::min (pitch.size(), sure.size());
    if (n == 0)
        return hz;
    // Where it falls to a half or a third for less than a second and comes back to where it was, it has only lost the octave.
    const auto cents = [] (double r) { return std::abs (1200.0 * std::log2 (r)); };
    const auto good = [&pitch] (std::size_t i) { return std::isfinite (pitch[i]) && pitch[i] > 0.0; };
    auto mended = pitch;
    std::vector<bool> again (n, false);
    for (std::size_t i = 1; i + 1 < n;)
    {
        if (! good (i - 1) || ! good (i) || sure[i - 1] < 0.5 || ! (sure[i] >= 0.3 && sure[i] < 0.95))
        {
            ++i;
            continue;
        }
        const double ratio = pitch[i - 1] / pitch[i], factor = std::abs (std::log2 (ratio / 2.0)) <= std::abs (std::log2 (ratio / 3.0)) ? 2.0 : 3.0;
        if (cents (ratio / factor) > 100.0)
        {
            ++i;
            continue;
        }
        auto j = i;
        for (; j < n && (double) (j - i) * kFrame < 1.0; ++j)
            if (! good (j) || ! (sure[j] >= 0.3 && sure[j] < 0.95) || cents (pitch[j] * factor / (j == i ? pitch[i - 1] : pitch[j - 1] * factor)) > 100.0)
                break;
        if (j > i && j < n && good (j) && sure[j] >= 0.5 && cents (pitch[j] / (pitch[j - 1] * factor)) <= 100.0 && cents (pitch[j] / pitch[i - 1]) <= 150.0)
        {
            for (auto k = i; k < j; ++k)
            {
                mended[k] *= factor;
                again[k] = true;
            }
            i = j + 1;
            continue;
        }
        ++i;
    }
    std::vector<double> when, what;
    for (std::size_t i = 0; i < n; ++i)
    {
        if (again[i] && mended[i] >= low && mended[i] <= high)
        {
            pitch[i] = mended[i];
            sure[i] = std::max (sure[i], kLeast);
        }
        if (sure[i] >= kLeast && good (i))
        {
            when.push_back ((double) i * kFrame);
            what.push_back (std::log2 (pitch[i]));
        }
    }
    if (when.empty())
        return hz;
    for (std::size_t t = 0; t < hz.size(); ++t)
    {
        const double at = (double) t * 0.01, k = at / kFrame;
        if (k > (double) (n - 1)) // beyond the last one nobody knows
            continue;
        const auto i = (std::size_t) k;
        if (sure[i] + (k - (double) i) * (sure[std::min (i + 1, n - 1)] - sure[i]) < kLeast)
            continue;
        const auto next = std::upper_bound (when.begin(), when.end(), at);
        const auto b = (std::size_t) (next - when.begin());
        const double octave = b == 0 ? what.front() : b == when.size() ? what.back() : what[b - 1] + (what[b] - what[b - 1]) * (at - when[b - 1]) / (when[b] - when[b - 1]);
        hz[t] = std::exp2 (octave);
    }
    return hz;
}

namespace
{
constexpr int kBatch = 256;  // moments that CREPE hears at once
constexpr int kWhole = 1216; // frames of a window of RMVPE with both of its surroundings, filled up
} // namespace

std::unique_ptr<WholePitch> WholePitch::open (const LargeNets::Setup& setup, PitchEar ear, double seconds, std::string& error)
{
    std::unique_ptr<WholePitch> p (new WholePitch);
    p->ear = ear;
    auto processor = setup;
    processor.card = -1;
    LargeNets here (setup), own (processor);
    switch (ear)
    {
        case PitchEar::Fcpe: p->any = own.open ("fcpe", {}, error); break;
        case PitchEar::Swift: p->any = own.open (setup.folder / "swiftf0.onnx", {}, error); break;
        case PitchEar::Crepe: p->any = here.open ("crepe", { { "moments", kBatch } }, error); break;
        case PitchEar::Rmvpe:
        {
            std::future<void> other;
            std::string trouble; // without the card the processor does it all
            if (setup.card >= 0 && seconds > 45.0)
                other = std::async (std::launch::async, [&] { p->whole = here.open ("rmvpe", { { "frames", kWhole } }, trouble); });
            p->any = own.open ("rmvpe", {}, error);
            if (other.valid())
                other.wait();
            break;
        }
    }
    return p->any != nullptr ? std::move (p) : nullptr;
}

bool WholePitch::hear (const std::vector<float>& x, HighNotes high, double ceiling, std::vector<double>& hz, const Progress& progress, std::string& error)
{
    auto& net = *any;
    const auto frames = (int) (x.size() / kHop) + 1;
    switch (ear)
    {
        case PitchEar::Fcpe: // its norm goes over all of a window, so they have to be the same ones as there
            return inWindows (x, hz, progress, error, [&net] (const std::vector<float>& piece, std::vector<double>& out, std::string& e) {
                const auto mel = melForFcpe (piece);
                std::vector<Array> y;
                if (! net.run ({ { { 1, mel.frames, mel.bands }, mel.rows } }, y, e) || ! answersIn (y, (std::size_t) mel.frames * kBins, "FCPE", e))
                    return false;
                out.clear();
                for (int t = 0; t < mel.frames; ++t)
                    out.push_back (fromFcpe (y[0].data.data() + (std::ptrdiff_t) t * kBins));
                return true;
            });
        case PitchEar::Crepe:
            return inWindows (x, hz, progress, error, [&net] (const std::vector<float>& piece, std::vector<double>& out, std::string& e) {
                const int n = (int) (piece.size() / kHop) + 1;
                std::vector<float> likely;
                std::vector<Array> in { { { kBatch, kMoment }, std::vector<float> ((std::size_t) kBatch * kMoment) } }, y;
                for (int from = 0; from < n; from += kBatch)
                {
                    momentsOf (piece, from, kBatch, in[0].data.data());
                    if (! net.run (in, y, e) || ! answersIn (y, (std::size_t) kBatch * kBins, "CREPE", e))
                        return false;
                    likely.insert (likely.end(), y[0].data.begin(), y[0].data.begin() + (std::ptrdiff_t) std::min (kBatch, n - from) * kBins);
                }
                out = wayThrough (likely, n);
                return true;
            });
        case PitchEar::Swift: return swiftOn (net, x, frames, hz, error) && (! progress || progress (1.0) || (error = "Stopped.", false));
        case PitchEar::Rmvpe: break;
    }
    // Its memory runs through the whole window from both ends, so the window has to be the same one, filled up to a multiple of 32 with its own mirror.
    const auto all = [&] (const std::vector<float>& sound, std::vector<double>& out, const Progress& p) {
        return inWindows (sound, out, p, error, [&] (const std::vector<float>& piece, std::vector<double>& some, std::string& e) {
            const auto mel = melForPitch (piece);
            const int n = mel.frames, wide = (n + 31) / 32 * 32;
            Array in { { 1, mel.bands, wide }, std::vector<float> ((std::size_t) mel.bands * (std::size_t) wide) };
            for (int t = 0; t < wide; ++t)
            {
                const int from = t < n ? t : std::max (0, 2 * n - 2 - t);
                for (int b = 0; b < mel.bands; ++b)
                    in.data[(std::size_t) b * (std::size_t) wide + (std::size_t) t] = mel.rows[(std::size_t) from * (std::size_t) mel.bands + (std::size_t) b];
            }
            std::vector<Array> y;
            if (! (whole != nullptr && wide == kWhole ? *whole : net).run ({ std::move (in) }, y, e) || ! answersIn (y, (std::size_t) wide * kBins, "RMVPE", e))
                return false;
            some.clear();
            for (int t = 0; t < n; ++t)
                some.push_back (fromRmvpe (y[0].data.data() + (std::ptrdiff_t) t * kBins));
            return true;
        });
    };
    if (! all (x, hz, [&] (double p) { return progress == nullptr || progress (high == HighNotes::Off ? p : 0.4 * p); }))
        return false;
    hz.resize ((std::size_t) frames, 0.0);
    if (high == HighNotes::Off)
        return true;
    // The same recording at half speed: what is an octave too high for the network is not any more. Two of its values are one of ours.
    std::vector<double> slow, guide ((std::size_t) frames, 0.0);
    if (! all (resampleQuickly (x, 16000.0, 32000.0), slow, [&] (double p) { return progress == nullptr || progress (0.4 + 0.6 * p); }))
        return false;
    for (std::size_t t = 0; t < guide.size(); ++t)
        if (2 * t < slow.size() && slow[2 * t] > 0.0)
            guide[t] = 2.0 * slow[2 * t];
    const auto cents = [] (double r) { return std::abs (1200.0 * std::log2 (r)); };
    for (std::size_t t = 0; t < guide.size(); ++t)
    {
        const double n = hz[t], g = guide[t];
        const bool both = n > 0.0 && g > 0.0, agree = both && cents (n / g) < 150.0, octave = both && ! agree && cents (2.0 * n / g) < 150.0, other = both && ! agree && ! octave, silent = n <= 0.0 && g > 0.0;
        if (high == HighNotes::Fold)
        {
            if ((other && g >= 990.0) || (silent && g >= 900.0))
                hz[t] = 0.5 * g;
        }
        else if (octave && g >= 460.0 && 2.0 * n <= ceiling)
            hz[t] = 2.0 * n;
        else if ((other && g >= 990.0 && g <= ceiling) || (silent && g >= 460.0 && g <= ceiling))
            hz[t] = g;
    }
    return true;
}

// ---- live -------------------------------------------------------------------------------------------------

std::unique_ptr<LivePitch> LivePitch::open (LargeNets& nets, PitchEar ear, int frames, int fresh, std::string& error)
{
    std::unique_ptr<LivePitch> p (new LivePitch);
    p->ear = ear;
    p->count = ear == PitchEar::Rmvpe ? (frames + 31) / 32 * 32 - 1 : frames; // its window has one frame more than that, which makes a multiple of 32
    p->renewed = std::min (p->count, fresh + 4);                              // and those whose moments reached beyond the end the last time
    auto setup = nets.where();
    if (ear == PitchEar::Swift)
    {
        setup.card = -1; // 135 kilobytes: the way to the card is longer than the work
        setup.threads = 1;
        LargeNets own (setup);
        p->net = own.open (setup.folder / "swiftf0.onnx", {}, error);
        return p->net != nullptr ? std::move (p) : nullptr;
    }
    const std::string name = fileOf (ear);
    const auto light = setup.folder / (name + ".live.card.onnx");
    std::error_code ec;
    if (! nets.has (name.c_str()))
    {
        error = "The network that hears the pitch (" + name + ") is not installed.";
        return nullptr;
    }
    const auto graph = setup.card >= 0 && std::filesystem::exists (light, ec) ? light : setup.folder / (name + ".onnx");
    p->net = nets.open (graph, { ear == PitchEar::Crepe ? std::pair<std::string, std::int64_t> { "moments", p->renewed } : std::pair<std::string, std::int64_t> { "frames", p->count + 1 } }, error);
    return p->net != nullptr ? std::move (p) : nullptr;
}

bool LivePitch::hear (const std::vector<float>& x, std::vector<double>& hz, std::string& error)
{
    if (x.size() != (std::size_t) count * kHop)
    {
        error = "The pitch is asked about another length.";
        return false;
    }
    hz.clear();
    std::vector<Array> y;
    switch (ear)
    {
        case PitchEar::Swift: return swiftOn (*net, x, count, hz, error);
        case PitchEar::Crepe:
        {
            // Every moment is heard for itself: only what is new is asked about.
            const auto all = (std::size_t) count * kBins;
            const bool first = known.size() != all;
            if (first)
                known.assign (all, 0.0f);
            else
                known.erase (known.begin(), known.begin() + (std::ptrdiff_t) (renewed - 4) * kBins), known.resize (all, 0.0f);
            std::vector<Array> in { { { renewed, kMoment }, std::vector<float> ((std::size_t) renewed * kMoment) } };
            for (int from = first ? count % renewed - renewed : count - renewed; from < count; from += renewed)
            {
                const int start = std::max (0, from);
                momentsOf (x, start, renewed, in[0].data.data());
                if (! net->run (in, y, error) || ! answersIn (y, (std::size_t) renewed * kBins, "CREPE", error))
                    return false;
                std::copy_n (y[0].data.begin(), (std::ptrdiff_t) std::min (renewed, count - start) * kBins, known.begin() + (std::ptrdiff_t) start * kBins);
            }
            hz = wayThrough (known, count);
            return true;
        }
        case PitchEar::Fcpe:
        {
            auto mel = melForFcpe (x);
            if (! net->run ({ { { 1, mel.frames, mel.bands }, std::move (mel.rows) } }, y, error) || ! answersIn (y, (std::size_t) (count + 1) * kBins, "FCPE", error))
                return false;
            for (int t = 0; t < count; ++t)
                hz.push_back (fromFcpe (y[0].data.data() + (std::ptrdiff_t) t * kBins));
            return true;
        }
        case PitchEar::Rmvpe:
        {
            const auto mel = melForPitch (x);
            Array in { { 1, mel.bands, count + 1 }, std::vector<float> ((std::size_t) mel.bands * (std::size_t) (count + 1)) };
            for (int t = 0; t <= count; ++t)
                for (int b = 0; b < mel.bands; ++b)
                    in.data[(std::size_t) b * (std::size_t) (count + 1) + (std::size_t) t] = mel.rows[(std::size_t) t * (std::size_t) mel.bands + (std::size_t) b];
            if (! net->run ({ std::move (in) }, y, error) || ! answersIn (y, (std::size_t) (count + 1) * kBins, "RMVPE", error))
                return false;
            for (int t = 0; t < count; ++t)
                hz.push_back (fromRmvpe (y[0].data.data() + (std::ptrdiff_t) t * kBins));
            return true;
        }
    }
    return false;
}
} // namespace zygote::large
