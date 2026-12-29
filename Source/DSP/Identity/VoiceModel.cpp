#include "DSP/Identity/VoiceModel.h"

#include "DSP/Core/Kernels.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <numeric>
#include <random>

namespace zygote::voice
{
namespace
{
constexpr std::size_t kSure = 1; // the fineness whose precision tells how sure an answer is

/** In-place Cholesky factor of a symmetric positive matrix (lower triangle, row after row). */
bool factorise (std::vector<double>& a, int n) noexcept
{
    for (int j = 0; j < n; ++j)
    {
        double* rj = a.data() + (std::ptrdiff_t) j * n;
        double d = rj[j];
        for (int k = 0; k < j; ++k)
            d -= rj[k] * rj[k];
        if (! (d > 0.0))
            return false;
        rj[j] = std::sqrt (d);
        for (int i = j + 1; i < n; ++i)
        {
            double* ri = a.data() + (std::ptrdiff_t) i * n;
            double s = ri[j];
            for (int k = 0; k < j; ++k)
                s -= ri[k] * rj[k];
            ri[j] = s / rj[j];
        }
    }
    return true;
}

/** Solves L L^T x = b in place. */
void substitute (const std::vector<double>& l, int n, double* b) noexcept
{
    for (int i = 0; i < n; ++i)
    {
        const double* r = l.data() + (std::ptrdiff_t) i * n;
        for (int k = 0; k < i; ++k)
            b[i] -= r[k] * b[k];
        b[i] /= r[i];
    }
    for (int i = n - 1; i >= 0; --i)
    {
        for (int k = i + 1; k < n; ++k)
            b[i] -= l[(std::size_t) (k * n + i)] * b[k];
        b[i] /= l[(std::size_t) (i * n + i)];
    }
}

/** Lower Cholesky factor of a large matrix of floats, row after row. The rows are worked through in blocks, so that what they are compared with
    stays in the cache. */
bool factoriseLarge (std::vector<float>& a, int n) noexcept
{
    constexpr int kRows = 64;
    const auto& k = kernels();
    const auto row = [&] (int i) { return a.data() + (std::ptrdiff_t) i * n; };
    for (int i0 = 0; i0 < n; i0 += kRows)
    {
        const int i1 = std::min (n, i0 + kRows);
        for (int j0 = 0; j0 < i0; j0 += kRows)
            for (int i = i0; i < i1; ++i)
                for (int j = j0; j < j0 + kRows; ++j)
                    row (i)[j] = (row (i)[j] - k.dot (row (i), row (j), j)) / row (j)[j];
        for (int i = i0; i < i1; ++i)
        {
            for (int j = i0; j < i; ++j)
                row (i)[j] = (row (i)[j] - k.dot (row (i), row (j), j)) / row (j)[j];
            const float d = row (i)[i] - k.dot (row (i), row (i), i);
            if (! (d > 0.0f))
                return false;
            row (i)[i] = std::sqrt (d);
        }
    }
    return true;
}

/** Solves L L^T x = b for `width` right sides that lie side by side: b[n][width]. */
void substituteLarge (const std::vector<float>& l, int n, float* b, int width) noexcept
{
    const auto take = [&] (int to, int from, float x) {
        const float* p = b + (std::ptrdiff_t) from * width;
        float* q = b + (std::ptrdiff_t) to * width;
        for (int c = 0; c < width; ++c)
            q[c] -= x * p[c];
    };
    const auto scale = [&] (int i) {
        const float x = 1.0f / l[(std::size_t) i * (std::size_t) n + (std::size_t) i];
        for (int c = 0; c < width; ++c)
            b[(std::ptrdiff_t) i * width + c] *= x;
    };
    for (int i = 0; i < n; ++i)
    {
        const float* r = l.data() + (std::ptrdiff_t) i * n;
        for (int k = 0; k < i; ++k)
            take (i, k, r[k]);
        scale (i);
    }
    for (int i = n - 1; i >= 0; --i)
    {
        scale (i);
        const float* r = l.data() + (std::ptrdiff_t) i * n;
        for (int k = 0; k < i; ++k)
            take (k, i, r[k]);
    }
}

/** An operator tells means, and a mean is calmer than any voice. The transport T carries its answers onto the distribution of voices,
    around c, what the voice does on average: y -> c + T (y - c). A matrix after a matrix is a matrix: the operator itself changes, and nothing
    has to be done while it sounds. rows: [80][n], the last column is the constant. */
void carry (float* rows, int n, const std::vector<float>& transport, const float* centre)
{
    std::vector<double> out ((std::size_t) (kBands * n), 0.0);
    for (int b = 0; b < kBands; ++b)
    {
        double* to = out.data() + (std::ptrdiff_t) b * n;
        for (int k = 0; k < kBands; ++k)
        {
            const double t = transport[(std::size_t) (b * kBands + k)];
            to[n - 1] -= t * centre[k];
            for (int r = 0; r < n; ++r)
                to[r] += t * rows[k * n + r];
        }
        to[n - 1] += centre[b];
    }
    std::transform (out.begin(), out.end(), rows, [] (double x) { return (float) x; });
}
} // namespace

std::uint64_t VoiceModel::nextSerial() noexcept
{
    static std::atomic<std::uint64_t> n { 0 };
    return ++n;
}

float VoiceMemory::step (float x) noexcept { return std::clamp (std::nearbyint (16.0f * x), -127.0f, 127.0f) / 16.0f; }

void VoiceMemory::store (const std::vector<std::array<float, (std::size_t) kContent>>& content, const std::vector<std::int8_t>& how, const std::vector<float>& back)
{
    count = (int) content.size();
    heard = how;
    keys.resize ((std::size_t) (count * kContent));
    lengths.assign ((std::size_t) count, 0.0f);
    for (std::size_t i = 0; i < content.size(); ++i)
        for (std::size_t c = 0; c < (std::size_t) kContent; ++c)
        {
            const float x = step (content[i][c]);
            keys[i * (std::size_t) kContent + c] = (std::int8_t) (16.0f * x);
            lengths[i] += x * x;
        }
    rest.assign ((std::size_t) blocks() * (std::size_t) (2 * kEnvelope * kBlock), 0);
    steps.assign ((std::size_t) blocks() * (std::size_t) (2 * kEnvelope), 0.0f);
    for (int k = 0; k < blocks(); ++k)
        for (int b = 0; b < kEnvelope; ++b)
        {
            const int n = std::min (kBlock, count - k * kBlock);
            const auto at = [&] (int i) { return back[(std::size_t) ((k * kBlock + i) * kEnvelope + b)]; };
            float most = 0.0f;
            for (int i = 0; i < n; ++i)
                most = std::max (most, std::abs (at (i)));
            const float s = std::max (most, 1.0e-12f) / 32000.0f;
            const int high = 2 * k * kEnvelope + b, low = high + kEnvelope;
            steps[(std::size_t) high] = 256.0f * s;
            steps[(std::size_t) low] = s;
            for (int i = 0; i < n; ++i)
            {
                const int v = (int) std::lround (at (i) / s), l = ((v + 128) & 255) - 128;
                rest[(std::size_t) (low * kBlock + i)] = (std::int8_t) l;
                rest[(std::size_t) (high * kBlock + i)] = (std::int8_t) ((v - l) / 256);
            }
        }
}

void VoiceMemory::distances (const float* content, Row& near) const noexcept
{
    static const auto sixteenths = [] { std::array<float, (std::size_t) kMost> s; s.fill (0.0625f); return s; }();
    std::array<float, (std::size_t) kContent> c;
    float length = 0.0f;
    for (std::size_t i = 0; i < c.size(); ++i)
    {
        c[i] = step (content[i]);
        length += c[i] * c[i];
    }
    kernels().multiplyBytes (keys.data(), sixteenths.data(), count, kContent, kContent, c.data(), near.data());
    for (int i = 0; i < count; ++i)
        near[(std::size_t) i] = std::max (0.0f, length + lengths[(std::size_t) i] - 2.0f * near[(std::size_t) i]);
}

void VoiceMemory::lean (const float* content, bool voiced, float share, float* out) const noexcept
{
    std::copy_n (content, kContent, out);
    if (count == 0 || share <= 0.0f)
        return;
    Row far;
    distances (content, far);
    std::array<int, (std::size_t) kNeighbours + 1> best;
    std::array<float, (std::size_t) kNeighbours + 1> value;
    best.fill (-1);
    value.fill (1.0e30f);
    for (int i = 0; i < count; ++i)
    {
        const float d = far[(std::size_t) i];
        if (d >= value.back() || (heard[(std::size_t) i] > 0) != voiced)
            continue;
        std::size_t at = best.size() - 1;
        for (; at > 0 && value[at - 1] > d; --at)
        {
            value[at] = value[at - 1];
            best[at] = best[at - 1];
        }
        value[at] = d;
        best[at] = i;
    }
    std::array<float, (std::size_t) kContent> mean {};
    float all = 0.0f;
    const float left = best.back() >= 0 ? 0.98f / std::max (value.back(), 0.25f) : 0.0f; // not all of it: equally near ones weigh the same
    for (std::size_t n = 0; n < (std::size_t) kNeighbours; ++n)
    {
        // What is hardly heard in the recording is no example of anything.
        const float w = best[n] >= 0 ? (1.0f / std::max (value[n], 0.25f) - left) * std::abs ((float) heard[(std::size_t) best[n]]) : 0.0f;
        if (w <= 0.0f)
            continue;
        const std::int8_t* k = keys.data() + (std::ptrdiff_t) best[n] * kContent;
        for (std::size_t c = 0; c < mean.size(); ++c)
            mean[c] += w * (float) k[c];
        all += w;
    }
    const float trust = share * (float) count / ((float) count + 600.0f);
    if (all > 0.0f)
        for (std::size_t c = 0; c < mean.size(); ++c)
            out[c] += trust * (mean[c] * 0.0625f / all - out[c]);
}

void VoiceMemory::recall (const float* content, float amount, float reach, float weight, float* y) const noexcept
{
    if (count == 0 || amount <= 0.0f || weight == 0.0f)
        return;
    Row near {}; // the end of the last block stays empty
    distances (content, near);
    const float narrow = -0.5f / (reach * reach);
    for (int i = 0; i < count; ++i)
        near[(std::size_t) i] = amount * std::exp (narrow * near[(std::size_t) i]);
    std::array<float, (std::size_t) kEnvelope> part;
    for (int k = 0; k < 2 * blocks(); ++k)
    {
        kernels().multiplyBytes (rest.data() + (std::ptrdiff_t) k * kEnvelope * kBlock, steps.data() + (std::ptrdiff_t) k * kEnvelope, kEnvelope, kBlock, kBlock, near.data() + (std::ptrdiff_t) (k / 2) * kBlock, part.data());
        for (int b = 0; b < kEnvelope; ++b)
            y[b] += weight * part[(std::size_t) b];
    }
}

void Movement::run (const CoreNet::Finish& f, const float* middle, float* y) noexcept
{
    if (f.taps == 0)
        return;
    const auto& table = bandCosines();
    std::array<float, (std::size_t) kEnvelope> d, moved {};
    for (std::size_t b = 0; b < d.size(); ++b)
        d[b] = y[b] - middle[b];
    at = (at + 1) % kLongestFilter;
    auto& now = past[(std::size_t) at];
    for (int p = 0; p < 2; ++p)
        kernels().multiply (table.there.data(), kBands, kBands, kBands, d.data() + p * kBands, now.data() + p * kBands);
    if (! filled)
        past.fill (std::array<float, (std::size_t) kEnvelope> (now)); // before the beginning the first frame stood still
    filled = true;
    for (int l = 0; l < f.taps; ++l)
    {
        const auto& then = past[(std::size_t) ((at - l + kLongestFilter) % kLongestFilter)];
        for (std::size_t p = 0; p < 2; ++p)
            for (std::size_t k = 0; k < (std::size_t) kBands; ++k)
                moved[p * (std::size_t) kBands + k] += f.time[p][k * (std::size_t) f.taps + (std::size_t) l] * then[p * (std::size_t) kBands + k];
    }
    for (int p = 0; p < 2; ++p)
        kernels().multiply (table.back.data(), kBands, kBands, kBands, moved.data() + p * kBands, d.data() + p * kBands);
    for (std::size_t b = 0; b < d.size(); ++b)
        y[b] = middle[b] + d[b];
}

void VoiceModel::tell (const float* features, float* out) const noexcept
{
    const int m = core->featureCount;
    kernels().multiply (matrix.data(), kEnvelope, m, m + 1, features, out);
    for (int b = 0; b < kEnvelope; ++b)
        out[b] += matrix[(std::size_t) (b * (m + 1) + m)];
}

void VoiceModel::show (const float* features, std::array<float, (std::size_t) kSurface>& out) const noexcept
{
    const auto m = (std::size_t) core->featureCount;
    for (std::size_t c = 0; c < out.size(); ++c)
    {
        const float* row = surface.data() + c * (m + 1);
        float y = row[m];
        for (std::size_t k = 0; k < m; ++k)
            y += row[k] * features[k];
        out[c] = y;
    }
}

void finishAnswer (const CoreNet& core, const float* middle, double sounding, Movement& movement, std::array<float, (std::size_t) kEnvelope>& y) noexcept
{
    movement.run (core.finish, middle, y.data());
    Envelope e;
    for (auto& v : y)
        v = std::clamp (v, -160.0f, 40.0f);
    std::copy_n (y.begin(), kBands, e.harmonic.begin());
    std::copy_n (y.begin() + kBands, kBands, e.noise.begin());
    const float l = loudnessOf (e, sounding);
    for (auto& v : y)
        v -= l;
}

void VoiceModel::answer (const float* features, const float* content, double sounding, Movement& movement, std::array<float, (std::size_t) kEnvelope>& out) const noexcept
{
    tell (features, out.data());
    memory.recall (content, core->finish.amount, core->finish.reach, 1.0f, out.data());
    finishAnswer (*core, middle.data(), sounding, movement, out);
}

float VoiceModel::confidence (const float* features) const noexcept
{
    // Variance left after the reference over the variance of the prior.
    const int m = core->featureCount;
    double after = 0.0, before = 0.0;
    std::size_t at = 0;
    for (int i = 0; i <= m; ++i)
    {
        const double x = i < m ? features[i] : 1.0;
        double row = 0.0;
        for (int j = 0; j < i; ++j)
            row += doubt[at++] * (double) features[j];
        after += x * (2.0 * row + doubt[at++] * x);
        before += x * x / core->hold[0][kSure][(std::size_t) i];
    }
    return (float) std::clamp (1.0 - after / std::max (before, 1.0e-12), 0.0, 1.0);
}

void bandsSeen (const std::vector<ReferenceTake>& takes, std::array<float, (std::size_t) kEnvelope>& seen)
{
    std::array<bool, (std::size_t) kBands> all;
    all.fill (true);
    std::vector<float> v;
    for (const auto& t : takes)
    {
        if (t.track.frames() < 10)
            continue;
        std::array<float, (std::size_t) kBands> top {}, low {};
        for (std::size_t b = 0; b < top.size(); ++b)
        {
            v.clear();
            for (const auto& p : t.track.plain)
                v.push_back (p[b]);
            const auto k = (std::ptrdiff_t) (0.98 * (double) (v.size() - 1) + 0.5);
            std::nth_element (v.begin(), v.begin() + k, v.end());
            top[b] = v[(std::size_t) k];
            const auto j = (std::ptrdiff_t) (0.10 * (double) (v.size() - 1) + 0.5);
            std::nth_element (v.begin(), v.begin() + j, v.end());
            low[b] = v[(std::size_t) j];
        }
        std::array<bool, (std::size_t) kBands> here;
        here.fill (true);
        for (int b = kBands - 1; b > 30; --b)
        {
            const auto i = (std::size_t) b;
            // A codec or a converter leaves a cliff, and digital silence beyond it; the steep slopes of a sung vowel are neither.
            if (low[i] < -145.0f && (top[i] < top[i - 3] - 22.0f || top[i] < -128.0f || (b < kBands - 1 && ! here[i + 1] && top[i] < top[i - 2] - 8.0f)))
                std::fill (here.begin() + b, here.end(), false);
        }
        for (std::size_t b = 0; b < all.size(); ++b)
            all[b] = all[b] && here[b];
    }
    for (std::size_t b = 0; b < all.size(); ++b)
        seen[b] = seen[b + (std::size_t) kBands] = all[b] ? 1.0f : 0.0f;
}

namespace
{
/** Fits the memory of a voice to what its operator (without the transport yet) leaves over in the kept sounds. Operator and memory together are
    the posterior mean of a Gaussian process with a linear and a local kernel. */
bool remember (VoiceModel& v, const std::vector<int>& kept, const std::vector<float>& features, const std::vector<std::array<float, (std::size_t) kEnvelope>>& envelopes, const std::vector<CoreInput>& inputs, const std::vector<Audibility>& heard)
{
    const auto& f = v.core->finish;
    const int count = (int) kept.size(), m = v.core->featureCount;
    // In mixed order: single sounds may be kept, sentences may not.
    std::vector<int> order ((std::size_t) count);
    std::iota (order.begin(), order.end(), 0);
    std::shuffle (order.begin(), order.end(), std::mt19937 (20261225u));
    std::vector<std::array<float, (std::size_t) kContent>> content ((std::size_t) count);
    std::vector<std::int8_t> how ((std::size_t) count);
    std::vector<float> left ((std::size_t) (count * kEnvelope)), lengths ((std::size_t) count, 0.0f);
    for (int i = 0; i < count; ++i)
    {
        const int from = order[(std::size_t) i], k = kept[(std::size_t) from];
        std::transform (inputs[(std::size_t) k].content.begin(), inputs[(std::size_t) k].content.end(), content[(std::size_t) i].begin(), VoiceMemory::step);
        const int loud = std::clamp ((int) std::lround (127.0f * heard[(std::size_t) k].noise), 1, 127);
        how[(std::size_t) i] = (std::int8_t) (inputs[(std::size_t) k].performance[0] > 0.5f ? loud : -loud);
        for (const float x : content[(std::size_t) i])
            lengths[(std::size_t) i] += x * x;
        float* l = left.data() + (std::ptrdiff_t) i * kEnvelope;
        v.tell (features.data() + (std::ptrdiff_t) from * m, l);
        for (int b = 0; b < kEnvelope; ++b)
            l[b] = v.seen[(std::size_t) b] != 0.0f ? envelopes[(std::size_t) k][(std::size_t) b] - l[b] : 0.0f;
    }
    std::vector<float> near ((std::size_t) count * (std::size_t) count), a, part ((std::size_t) (count * kBands)), back (left.size(), 0.0f);
    const float narrow = -0.5f / (f.reach * f.reach);
    for (int i = 0; i < count; ++i)
        for (int j = 0; j <= i; ++j)
            near[(std::size_t) i * (std::size_t) count + (std::size_t) j] = f.amount * std::exp (narrow * std::max (0.0f, lengths[(std::size_t) i] + lengths[(std::size_t) j] - 2.0f * kernels().dot (content[(std::size_t) i].data(), content[(std::size_t) j].data(), kContent)));
    std::vector<float> root ((std::size_t) count);
    for (int p = 0; p < 2; ++p)
    {
        // Frames that are hardly heard have hardly a say: (S K S + 1) x = S rest, S the root of their weights.
        for (int i = 0; i < count; ++i)
        {
            const auto& h = heard[(std::size_t) kept[(std::size_t) order[(std::size_t) i]]];
            root[(std::size_t) i] = std::sqrt (p == 0 ? h.harmonic : h.noise);
        }
        a = near;
        for (int i = 0; i < count; ++i)
        {
            float* row = a.data() + (std::ptrdiff_t) i * count;
            for (int j = 0; j <= i; ++j)
                row[j] *= root[(std::size_t) i] * root[(std::size_t) j];
            row[i] += 1.0f;
            for (int b = 0; b < kBands; ++b)
                part[(std::size_t) (i * kBands + b)] = root[(std::size_t) i] * left[(std::size_t) (i * kEnvelope + p * kBands + b)];
        }
        if (! factoriseLarge (a, count))
            return false;
        substituteLarge (a, count, part.data(), kBands);
        // The transport belongs to the answer as a whole: here to its second part.
        for (int i = 0; i < count; ++i)
        {
            float* x = part.data() + (std::ptrdiff_t) i * kBands;
            for (int b = 0; b < kBands; ++b)
                x[b] *= root[(std::size_t) i];
            float* to = back.data() + (std::ptrdiff_t) i * kEnvelope + p * kBands;
            if (f.taps > 0)
                kernels().multiply (f.bands[(std::size_t) p].data(), kBands, kBands, kBands, x, to);
            else
                std::copy_n (x, kBands, to);
        }
    }
    v.memory.store (content, how, back);
    return true;
}
} // namespace

std::shared_ptr<const VoiceModel> buildVoice (std::shared_ptr<const CoreNet> core, const std::vector<ReferenceTake>& takes, double hold, std::string& error, const std::function<bool (double)>& progress, FitReport* report)
{
    auto v = std::make_shared<VoiceModel>();
    v->serial = VoiceModel::nextSerial();
    v->core = core;
    std::vector<const Track*> tracks;
    for (const auto& t : takes)
        tracks.push_back (&t.track);
    if (! normalOf (tracks, v->normal))
    {
        error = "There is too little voice in this recording.";
        return nullptr;
    }
    bandsSeen (takes, v->seen);

    // Everything as the networks hear it.
    std::vector<std::array<float, (std::size_t) kEnvelope>> envelopes;
    std::vector<CoreInput> inputs;
    std::vector<Audibility> heard;
    std::vector<double> pitches;
    for (const auto& t : takes)
    {
        PerformanceReader reader;
        for (int i = 0; i < t.track.frames(); ++i)
        {
            const auto k = (std::size_t) i;
            const double f0 = t.track.f0[k];
            auto& in = inputs.emplace_back();
            if (k < t.content.size())
                in.content = t.content[k];
            reader.read (f0, t.track.slope[k], t.track.voicing[k], t.track.loudness[k], styleOf (t.track.envelope[k], f0), v->normal, f0, in.performance);
            relative (t.track.envelope[k], t.track.loudness[k], envelopes.emplace_back());
            for (std::size_t b = 0; b < v->seen.size(); ++b)
                if (v->seen[b] == 0.0f)
                    envelopes.back()[b] = -45.0f;
            heard.push_back (audibilityOf (t.track.loudness[k], v->normal.top, f0 > 0.0));
            v->seconds += heard.back().noise * kFrameSeconds;
            v->voicedSeconds += heard.back().harmonic * kFrameSeconds;
            if (heard.back().harmonic > 0.5f)
                pitches.push_back (f0);
        }
    }
    if (v->voicedSeconds < 0.7)
    {
        error = "There is too little voice in this recording: at least one second is needed, ten are better.";
        return nullptr;
    }
    std::sort (pitches.begin(), pitches.end());
    if (! pitches.empty())
    {
        v->lowestHz = pitches[pitches.size() * 3 / 100]; // creaks and slips of the tracker lie beyond
        v->highestHz = pitches[pitches.size() - 1 - pitches.size() * 3 / 100];
    }
    v->vector = core->identify (envelopes, inputs);
    v->steering = core->steer (v->vector.data());

    // Normal equations of the regression, harmonics and noise apart, and in five parts that take turns every ten seconds: what one
    // part says can then be told by a voice that has not heard it.
    constexpr int kFolds = 5, kTurn = 861;
    const int m = core->featureCount, n = m + 1, folds = report != nullptr && v->voicedSeconds >= 30.0 ? kFolds : 1;
    struct Sums
    {
        std::vector<double> a, b; // phi phi^T, phi r^T
        double r2 = 0.0, w = 0.0;
        void add (const Sums& s, double sign)
        {
            for (std::size_t i = 0; i < a.size(); ++i)
                a[i] += sign * s.a[i];
            for (std::size_t i = 0; i < b.size(); ++i)
                b[i] += sign * s.b[i];
            r2 += sign * s.r2;
            w += sign * s.w;
        }
    };
    const Sums nothing { std::vector<double> ((std::size_t) (n * n), 0.0), std::vector<double> ((std::size_t) (n * kBands), 0.0) };
    std::array<std::vector<Sums>, 2> part { std::vector<Sums> ((std::size_t) folds, nothing), std::vector<Sums> ((std::size_t) folds, nothing) };
    CoreStream stream;
    stream.prepare (core);
    std::vector<float> phi ((std::size_t) n, 1.0f), common ((std::size_t) kEnvelope);
    // The sounds that the memory will keep, evenly over everything that is heard, and their features until the operator is known.
    std::vector<int> kept, placeOf (inputs.size(), -1);
    if (core->finish.amount > 0.0f)
    {
        std::vector<int> all;
        for (std::size_t k = 0; k < heard.size(); ++k)
            if (heard[k].noise > 0.05f)
                all.push_back ((int) k);
        const auto count = std::min (all.size(), (std::size_t) VoiceMemory::kMost);
        for (std::size_t i = 0; i < count; ++i)
        {
            kept.push_back (all[count < 2 ? 0 : (std::size_t) std::llround ((double) i * (double) (all.size() - 1) / (double) (count - 1))]);
            placeOf[(std::size_t) kept.back()] = (int) i;
        }
    }
    std::vector<float> keptFeatures (kept.size() * (std::size_t) m, 0.0f);
    std::vector<double> surface; // phi (what the common voice does not know of the surface)^T
    if (! core->finish.surface.empty() && std::all_of (takes.begin(), takes.end(), [] (const ReferenceTake& t) { return t.surface.size() == (std::size_t) t.track.frames() * (std::size_t) kSurface; }))
        surface.assign ((std::size_t) (n * kSurface), 0.0);
    std::size_t start = 0;
    for (const auto& t : takes)
    {
        const int frames = t.track.frames();
        stream.reset();
        for (int i = 0; i < frames + core->lookahead; ++i)
        {
            const int at = stream.push (i < frames ? &inputs[start + (std::size_t) i] : nullptr, v->steering, phi.data());
            if (at < 0 || at >= frames)
                continue;
            const auto k = start + (std::size_t) at;
            if (placeOf[k] >= 0)
                std::copy_n (phi.begin(), m, keptFeatures.begin() + (std::ptrdiff_t) placeOf[k] * m);
            if (const double w = heard[k].noise; ! surface.empty() && w > 1.0e-4)
            {
                std::array<double, (std::size_t) kSurface> r;
                std::copy_n (t.surface.data() + at * kSurface, kSurface, r.begin());
                for (int i2 = 0; i2 < n; ++i2)
                    for (int c = 0; c < kSurface; ++c)
                        r[(std::size_t) c] -= (double) phi[(std::size_t) i2] * core->finish.surface[(std::size_t) (i2 * kSurface + c)];
                for (int i2 = 0; i2 < n; ++i2)
                    for (int c = 0; c < kSurface; ++c)
                        surface[(std::size_t) (i2 * kSurface + c)] += w * phi[(std::size_t) i2] * r[(std::size_t) c];
            }
            core->base.run (phi.data(), common.data());
            for (int p = 0; p < 2; ++p)
            {
                const double w = p == 0 ? heard[k].harmonic : heard[k].noise;
                if (w < 1.0e-4)
                    continue;
                auto& sums = part[(std::size_t) p][(k / kTurn) % (std::size_t) folds];
                sums.w += w;
                std::array<double, (std::size_t) kBands> r;
                for (int c = 0; c < kBands; ++c)
                {
                    r[(std::size_t) c] = envelopes[k][(std::size_t) (p * kBands + c)] - common[(std::size_t) (p * kBands + c)];
                    sums.r2 += w * r[(std::size_t) c] * r[(std::size_t) c];
                }
                for (int i2 = 0; i2 < n; ++i2)
                {
                    const double x = w * phi[(std::size_t) i2];
                    double* row = sums.a.data() + (std::ptrdiff_t) i2 * n;
                    for (int c = 0; c <= i2; ++c)
                        row[c] += x * phi[(std::size_t) c];
                    double* right = sums.b.data() + (std::ptrdiff_t) i2 * kBands;
                    for (int c = 0; c < kBands; ++c)
                        right[c] += x * r[(std::size_t) c];
                }
            }
        }
        start += (std::size_t) frames;
        if (progress && ! progress (0.8 * (double) start / (double) inputs.size()))
        {
            error = "Stopped.";
            return nullptr;
        }
    }
    // The operator for given sums: a becomes a Cholesky factor (of the fineness that tells how sure an answer is), b the answer, feature after
    // feature. Every fineness of the bands has a prior of its own, so the work is done in the cosines.
    const auto& table = bandCosines();
    const auto turn = [&] (std::vector<double>& b, const std::array<float, (std::size_t) (kBands * kBands)>& by) {
        std::array<double, (std::size_t) kBands> x;
        for (int r = 0; r < n; ++r)
        {
            double* row = b.data() + (std::ptrdiff_t) r * kBands;
            std::copy_n (row, kBands, x.begin());
            for (int c = 0; c < kBands; ++c)
            {
                double y = 0.0;
                for (int k = 0; k < kBands; ++k)
                    y += (double) by[(std::size_t) (c * kBands + k)] * x[(std::size_t) k];
                row[c] = y;
            }
        }
    };
    const auto solve = [&] (Sums& s, int p, double strict) {
        turn (s.b, table.there);
        std::vector<double> x ((std::size_t) n), sure;
        for (std::size_t g = 0; g < (std::size_t) kFinenesses; ++g)
        {
            auto a = s.a;
            for (int r = 0; r < n; ++r)
                a[(std::size_t) (r * n + r)] += strict * core->hold[(std::size_t) p][g][(std::size_t) r];
            if (! factorise (a, n))
                return false;
            for (int c = kFineness[g]; c < kFineness[g + 1]; ++c)
            {
                for (int r = 0; r < n; ++r)
                    x[(std::size_t) r] = s.b[(std::size_t) (r * kBands + c)];
                substitute (a, n, x.data());
                for (int r = 0; r < n; ++r)
                    s.b[(std::size_t) (r * kBands + c)] = x[(std::size_t) r];
            }
            if (g == kSure)
                sure = std::move (a);
        }
        s.a = std::move (sure);
        turn (s.b, table.back);
        return true;
    };
    // Squared error of an answer w on sums it may never have seen: r2 - 2 <w, b> + <w, a w>.
    const auto errorOf = [&] (const Sums& s, const std::vector<double>& w) {
        double e = s.r2;
        for (std::size_t i = 0; i < w.size(); ++i)
            e -= 2.0 * w[i] * s.b[i];
        for (int i = 0; i < n; ++i)
            for (int j = 0; j <= i; ++j)
            {
                const double q = s.a[(std::size_t) (i * n + j)] * (i == j ? 1.0 : 2.0);
                double inner = 0.0;
                for (int c = 0; c < kBands; ++c)
                    inner += w[(std::size_t) (i * kBands + c)] * w[(std::size_t) (j * kBands + c)];
                e += q * inner;
            }
        return std::max (e, 0.0);
    };
    double strict[2] { hold, hold };
    std::array<Sums, 2> all { nothing, nothing };
    for (std::size_t p = 0; p < 2; ++p)
        for (const auto& f : part[p])
            all[p].add (f, 1.0);
    if (folds > 1)
    {
        double told = 0.0, plain = 0.0, less = 0.0, weight = 0.0;
        for (int p = 0; p < 2; ++p)
        {
            const auto i = (std::size_t) p;
            const auto trial = [&] (double h, bool half) { // half: from two parts, against the four of the full trial
                double e = 0.0;
                for (int f = 0; f < folds; ++f)
                {
                    Sums s = half ? nothing : all[i];
                    if (half)
                        for (const int g : { (f + 1) % folds, (f + 3) % folds })
                            s.add (part[i][(std::size_t) g], 1.0);
                    else
                        s.add (part[i][(std::size_t) f], -1.0);
                    e += solve (s, p, h) ? errorOf (part[i][(std::size_t) f], s.b) : part[i][(std::size_t) f].r2;
                }
                return e;
            };
            double best = 1.0e300;
            for (const double h : { 0.25, 0.5, 1.0, 2.0, 4.0 })
            {
                const double e = trial (h * hold, false);
                if (e < best)
                {
                    best = e;
                    strict[p] = h * hold;
                }
                if (progress && ! progress (0.8 + 0.1 * p + 0.02 * h))
                {
                    error = "Stopped.";
                    return nullptr;
                }
            }
            told += best;
            less += trial (strict[p], true);
            plain += all[i].r2;
            weight += all[i].w * kBands;
        }
        report->measured = true;
        report->heldOut = std::sqrt (told / std::max (weight, 1.0));
        report->common = std::sqrt (plain / std::max (weight, 1.0));
        report->doubling = std::sqrt (less / std::max (weight, 1.0)) - report->heldOut;
        report->holdHarmonic = strict[0];
        report->holdNoise = strict[1];
    }
    if (! surface.empty())
    {
        // One more regression on the same features, with the trust that the breath of a voice deserves (hold [1][1]).
        auto a = all[1].a;
        for (int r = 0; r < n; ++r)
            a[(std::size_t) (r * n + r)] += strict[1] * core->hold[1][1][(std::size_t) r];
        if (factorise (a, n))
        {
            v->surface.assign ((std::size_t) (kSurface * n), 0.0f);
            std::vector<double> x ((std::size_t) n);
            for (int c = 0; c < kSurface; ++c)
            {
                for (int r = 0; r < n; ++r)
                    x[(std::size_t) r] = surface[(std::size_t) (r * kSurface + c)];
                substitute (a, n, x.data());
                for (int r = 0; r < n; ++r)
                    v->surface[(std::size_t) (c * n + r)] = (float) x[(std::size_t) r] + core->finish.surface[(std::size_t) (r * kSurface + c)];
            }
        }
    }
    v->matrix.assign ((std::size_t) (kEnvelope * n), 0.0f);
    for (int p = 0; p < 2; ++p)
    {
        auto& s = all[(std::size_t) p];
        // The mean of the features where the reference speaks: the last feature is the constant.
        std::vector<double> mean (s.a.end() - n, s.a.end());
        for (auto& x : mean)
            x /= std::max (s.w, 1.0e-6);
        if (! solve (s, p, strict[p]))
        {
            error = "The voice could not be fitted.";
            return nullptr;
        }
        std::array<double, (std::size_t) kBands> sum {};
        for (std::size_t k = 0; k < envelopes.size(); ++k)
            if (const double w = p == 0 ? heard[k].harmonic : heard[k].noise; w > 0.0)
                for (std::size_t c = 0; c < sum.size(); ++c)
                    sum[c] += w * envelopes[k][(std::size_t) (p * kBands) + c];
        for (int c = 0; c < kBands; ++c)
        {
            const int band = p * kBands + c;
            const bool here = v->seen[(std::size_t) band] != 0.0f;
            double told = 0.0;
            for (int r = 0; r < n; ++r)
            {
                const double base = r < m ? core->base.weight[(std::size_t) (band * m + r)] : core->base.bias[(std::size_t) band];
                const double w = base + (here ? s.b[(std::size_t) (r * kBands + c)] : 0.0);
                v->matrix[(std::size_t) (band * n + r)] = (float) w;
                told += w * mean[(std::size_t) r];
            }
            // What the voice does on average; where the reference has no such band, what the operator says on average.
            v->middle[(std::size_t) band] = (float) (here ? sum[(std::size_t) c] / std::max (s.w, 1.0e-6) : told);
        }
    }
    if (! kept.empty() && ! remember (*v, kept, keptFeatures, envelopes, inputs, heard))
    {
        error = "The voice could not be fitted.";
        return nullptr;
    }
    if (core->finish.taps > 0)
        for (std::size_t p = 0; p < 2; ++p)
            carry (v->matrix.data() + (std::ptrdiff_t) (p * (std::size_t) kBands) * n, n, core->finish.bands[p], v->middle.data() + p * (std::size_t) kBands);
    // Inverse of the harmonic precision for the confidence.
    std::vector<double> inverse ((std::size_t) (n * n)), x ((std::size_t) n);
    for (int c = 0; c < n; ++c)
    {
        std::fill (x.begin(), x.end(), 0.0);
        x[(std::size_t) c] = 1.0;
        substitute (all[0].a, n, x.data());
        for (int r = 0; r < n; ++r)
            inverse[(std::size_t) (r * n + c)] = x[(std::size_t) r];
    }
    for (int r = 0; r < n; ++r)
        for (int c = 0; c <= r; ++c)
            v->doubt.push_back ((float) inverse[(std::size_t) (r * n + c)]);
    if (progress)
        progress (1.0);
    return v;
}
} // namespace zygote::voice
