#include "Large/LargeNets.h"

#include "Large/Scribe.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iterator>

namespace zygote::large
{
bool LargeNets::has (const char* name) const
{
    std::error_code ec;
    for (const char* e : { ".onnx", ".weights", ".txt", ".check" })
        if (! std::filesystem::exists (setup.folder / (std::string (name) + e), ec))
            return false;
    return true;
}

std::string LargeNets::table (const char* name) const
{
    std::ifstream in (setup.folder / (std::string (name) + ".txt"), std::ios::binary);
    return { std::istreambuf_iterator<char> (in), {} };
}

std::vector<char> LargeNets::beside (const char* file) const
{
    std::ifstream in (setup.folder / file, std::ios::binary);
    return { std::istreambuf_iterator<char> (in), {} };
}

std::unique_ptr<Network> LargeNets::open (const std::filesystem::path& graph, std::vector<std::pair<std::string, std::int64_t>> sizes, std::string& error)
{
    if (runtime == nullptr)
        runtime = Runtime::open (setup.library, error);
    if (runtime == nullptr)
        return nullptr;
    Runtime::Options o;
    o.card = setup.card;
    o.threads = setup.threads;
    o.sizes = std::move (sizes); // every piece has the same length: a card then plans the whole graph once
    return runtime->network (graph, o, error);
}

std::unique_ptr<Network> LargeNets::open (const char* name, const char* size, std::int64_t length, std::string& error) { return open (name, { { size, length } }, error); }

std::unique_ptr<Network> LargeNets::open (const char* name, std::vector<std::pair<std::string, std::int64_t>> sizes, std::string& error)
{
    if (! has (name))
    {
        error = std::string ("The weights of ") + name + " are not installed.";
        return nullptr;
    }
    // Some have a graph of their own for graphics cards, which reckons with 16 bits: twice as fast, half the memory.
    const auto card = setup.folder / (std::string (name) + ".card.onnx");
    std::error_code ec;
    return open (setup.card >= 0 && std::filesystem::exists (card, ec) ? card : setup.folder / (std::string (name) + ".onnx"), std::move (sizes), error);
}

Network* LargeNets::keep (const char* name, std::vector<std::pair<std::string, std::int64_t>> sizes, std::string& error)
{
    for (const auto& [n, net] : kept)
        if (n == name)
            return net.get();
    auto net = open (name, std::move (sizes), error);
    return net == nullptr ? nullptr : kept.emplace_back (name, std::move (net)).second.get();
}

bool LargeNets::vectors (const char* name, int width, const std::vector<float>& x, std::vector<float>& rows, const Progress& progress, std::string& error)
{
    // Pieces of 20 s, of which a second at both ends is only there to be listened to.
    constexpr std::int64_t kPiece = 22 * 16000, kOver = 16000, kStep = 320;
    const auto net = open (name, "samples", kPiece, error);
    if (net == nullptr)
        return false;
    const auto n = (std::int64_t) x.size(), count = std::max<std::int64_t> (2, (n - 80) / kStep);
    rows.assign ((std::size_t) (count * width), 0.0f);
    Array in { { 1, kPiece }, std::vector<float> ((std::size_t) kPiece) };
    std::vector<Array> y;
    for (std::int64_t from = -kOver; from + kOver < n; from += kPiece - 2 * kOver)
    {
        for (std::int64_t i = 0; i < kPiece; ++i)
            in.data[(std::size_t) i] = from + i >= 0 && from + i < n ? x[(std::size_t) (from + i)] : 0.0f;
        if (! net->run ({ in }, y, error))
            return false;
        const auto got = y.empty() || y[0].shape.size() != 3 ? 0 : y[0].shape[1];
        if (got < (kPiece - 80) / kStep - 1 || y[0].shape[2] != width)
        {
            error = std::string (name) + " answers in another shape.";
            return false;
        }
        const std::int64_t first = kOver / kStep, last = (kPiece - kOver) / kStep, at = from / kStep;
        for (std::int64_t k = from < 0 ? -at : first; k < std::min (last, got); ++k)
            if (at + k >= 0 && at + k < count)
                std::copy_n (y[0].data.data() + k * width, width, rows.begin() + (std::ptrdiff_t) ((at + k) * width));
        if (progress && ! progress (std::min (1.0, (double) (from + kPiece - kOver) / (double) n)))
        {
            error = "Stopped.";
            return false;
        }
    }
    return true;
}

bool LargeNets::phones (const std::vector<float>& x, std::vector<float>& rows, const Progress& progress, std::string& error) { return vectors ("contentvec", 768, x, rows, progress, error); }

bool LargeNets::content (const std::vector<float>& x, int frames, std::vector<std::array<float, (std::size_t) kContent>>& out, const Progress& progress, std::string& error)
{
    std::vector<float> slow;
    if (! vectors ("hubert", kContent, x, slow, progress, error))
        return false;
    // From 50 vectors a second (centres at 12.5 ms + 20 ms i) to the frames (centres at (t + 1/2) 512 / 44100 s).
    out.resize ((std::size_t) frames);
    for (std::size_t t = 0; t < out.size(); ++t)
    {
        const double p = std::clamp ((((double) t + 0.5) * 512.0 / 44100.0 - 0.0125) / 0.02, 0.0, (double) (slow.size() / (std::size_t) kContent) - 1.001);
        const auto k = (std::size_t) p;
        const auto u = (float) (p - (double) k);
        const float *a = slow.data() + k * (std::size_t) kContent, *b = a + kContent;
        for (std::size_t c = 0; c < (std::size_t) kContent; ++c)
            out[t][c] = a[c] + u * (b[c] - a[c]);
    }
    return true;
}

bool LargeNets::words (const std::vector<float>& x, std::vector<float>& rows, const Progress& progress, std::string& error, bool ruined, const Script* script)
{
    // It always hears 30 s. Five of them belong to the piece before: they are only there to be listened to.
    constexpr std::size_t kPiece = 480000, kOver = 80000, kStep = 320, kWidth = 768;
    // With a text the ear that can read; without one the ear that has always worked, to the last bit.
    const bool told = ruined && script != nullptr && ! script->words.empty() && has ("restorer_told");
    auto* const net = keep (told ? "restorer_told" : ruined && has ("restorer_ear") ? "restorer_ear" : "whisper", {}, error);
    if (net == nullptr)
        return false;
    rows.clear();
    const bool reads = net->width ("code") == (std::int64_t) Letters::kMost; // it can be told what is said
    std::vector<Array> y, in { { { 1, 80, 3000 }, std::vector<float> (80 * 3000) } };
    for (std::size_t from = 0; from == 0 || from + kOver < x.size(); from += kPiece - kOver)
    {
        const auto mel = melForWords (x, from);
        for (std::size_t t = 0; t < 3000; ++t)
            for (std::size_t b = 0; b < 80; ++b)
                in[0].data[b * 3000 + t] = mel.rows[t * 80 + b];
        in.resize (1);
        if (reads)
        {
            auto l = lettersOf (script != nullptr ? *script : Script {}, x, from);
            for (auto* v : { &l.code, &l.when, &l.last, &l.sure })
                in.push_back ({ { 1, (std::int64_t) Letters::kMost }, std::move (*v) });
        }
        if (! net->run (in, y, error))
            return false;
        if (y.empty() || y[0].data.size() != 1500 * kWidth)
        {
            error = "Whisper answers in another shape.";
            return false;
        }
        const std::size_t first = from == 0 ? 0 : kOver / kStep, last = std::min<std::size_t> (1500, std::min (kPiece, x.size() - from) / kStep + 1);
        rows.insert (rows.end(), y[0].data.begin() + (std::ptrdiff_t) (first * kWidth), y[0].data.begin() + (std::ptrdiff_t) (std::max (first, last) * kWidth));
        if (progress && ! progress (std::min (1.0, (double) (from + kPiece) / (double) std::max<std::size_t> (x.size(), 1))))
        {
            error = "Stopped.";
            return false;
        }
    }
    return true;
}

bool LargeNets::who (const std::vector<float>& x, std::array<float, 192>& out, const Progress& progress, std::string& error)
{
    auto bank = bankForWho (x);
    if (bank.frames < 20)
    {
        error = "The recording is too short to tell who speaks.";
        return false;
    }
    const auto bands = (std::size_t) bank.bands;
    while (bank.frames < 200) // the network looks at hundreds of rows: a short sound is told twice
    {
        const auto once = bank.rows;
        bank.rows.insert (bank.rows.end(), once.begin(), once.end());
        bank.frames *= 2;
    }
    const int size = std::min (1000, bank.frames / 200 * 200), count = (bank.frames + size - 1) / size;
    const auto net = open ("campplus", "frames", size, error);
    if (net == nullptr)
        return false;
    out.fill (0.0f);
    std::vector<Array> y;
    for (int p = 0; p < count; ++p)
    {
        const int from = count > 1 ? (int) ((std::int64_t) p * (bank.frames - size) / (count - 1)) : (bank.frames - size) / 2;
        Array in { { 1, size, bank.bands }, { bank.rows.begin() + (std::ptrdiff_t) from * bank.bands, bank.rows.begin() + (std::ptrdiff_t) (from + size) * bank.bands } };
        for (std::size_t b = 0; b < bands; ++b)
        {
            double mean = 0.0;
            for (std::size_t t = 0; t < (std::size_t) size; ++t)
                mean += in.data[t * bands + b] / size;
            for (std::size_t t = 0; t < (std::size_t) size; ++t)
                in.data[t * bands + b] -= (float) mean;
        }
        if (! net->run ({ in }, y, error))
            return false;
        if (y.empty() || y[0].data.size() != out.size())
        {
            error = "CAMPPlus answers in another shape.";
            return false;
        }
        for (std::size_t i = 0; i < out.size(); ++i)
            out[i] += y[0].data[i] / (float) count;
        if (progress && ! progress ((double) (p + 1) / count))
        {
            error = "Stopped.";
            return false;
        }
    }
    return true;
}

namespace
{
/** The mean of nine fifths of a semitone around the most likely one. p: 360 likelihoods. */
voice::PitchHint hintOf (const float* p)
{
    constexpr int kBins = 360;
    const int top = (int) (std::max_element (p, p + kBins) - p);
    double sum = 0.0, weight = 0.0;
    for (int k = std::max (0, top - 4); k <= std::min (kBins - 1, top + 4); ++k)
    {
        sum += p[k] * (20.0 * k + 1997.3794084376191);
        weight += p[k];
    }
    return { p[top] > 0.03f ? (float) (10.0 * std::exp2 (sum / weight / 1200.0)) : 0.0f, p[top] };
}
} // namespace

std::vector<voice::PitchHint> LargeNets::hintsOf (const std::vector<float>& likely, int rows)
{
    std::vector<voice::PitchHint> out;
    for (int t = 0; t < rows && ((std::size_t) t + 1) * 360 <= likely.size(); ++t)
        out.push_back (hintOf (likely.data() + (std::ptrdiff_t) t * 360));
    return out;
}

bool LargeNets::pitch (const std::vector<float>& x, std::vector<voice::PitchHint>& out, const Progress& progress, std::string& error)
{
    constexpr int kPiece = 1024, kOver = 64, kBins = 360; // 10 s; the network sees 32 frames as one at its narrowest place
    auto* const net = keep ("rmvpe", { { "frames", kPiece } }, error);
    if (net == nullptr)
        return false;
    const auto mel = melForPitch (x);
    out.assign ((std::size_t) mel.frames, {});
    Array in { { 1, mel.bands, kPiece }, std::vector<float> ((std::size_t) (mel.bands * kPiece)) };
    std::vector<Array> y;
    for (int from = 0; from < mel.frames; from += kPiece - 2 * kOver)
    {
        const int start = std::max (0, from - kOver);
        for (int t = 0; t < kPiece; ++t)
            for (int b = 0; b < mel.bands; ++b)
                in.data[(std::size_t) (b * kPiece + t)] = start + t < mel.frames ? mel.rows[(std::size_t) ((start + t) * mel.bands + b)] : 0.0f;
        if (! net->run ({ in }, y, error))
            return false;
        if (y.empty() || y[0].data.size() != (std::size_t) (kPiece * kBins))
        {
            error = "RMVPE answers in another shape.";
            return false;
        }
        for (int t = from; t < std::min (mel.frames, from + kPiece - 2 * kOver); ++t)
        {
            out[(std::size_t) t] = hintOf (y[0].data.data() + (std::ptrdiff_t) (t - start) * kBins);
        }
        if (progress && ! progress (std::min (1.0, (double) (from + kPiece) / mel.frames)))
        {
            error = "Stopped.";
            return false;
        }
    }
    return true;
}

bool LargeNets::sound (const MelRows& mel, std::vector<float>& out, const Progress& progress, std::string& error)
{
    constexpr int kPiece = 640, kOver = 24, kHop = 512; // 7.4 s, 0.28 s of them on both sides thrown away or cross-faded
    const auto net = open ("bigvgan", "frames", kPiece, error);
    if (net == nullptr)
        return false;
    out.assign ((std::size_t) mel.frames * (std::size_t) kHop, 0.0f);
    std::vector<float> weight (out.size(), 0.0f);
    Array in { { 1, mel.bands, kPiece }, std::vector<float> ((std::size_t) (mel.bands * kPiece)) };
    std::vector<Array> y;
    const int step = kPiece - 2 * kOver;
    for (int from = -kOver; from + kOver < mel.frames; from += step)
    {
        float top = -100.0f;
        for (int t = 0; t < kPiece; ++t)
            for (int b = 0; b < mel.bands; ++b)
                top = std::max (top, in.data[(std::size_t) (b * kPiece + t)] = mel.rows[(std::size_t) (std::clamp (from + t, 0, mel.frames - 1) * mel.bands + b)]);
        if (top < std::log (1.1e-5f)) // seconds without any sound
            y = { { { 1, 1, kPiece * kHop }, std::vector<float> ((std::size_t) (kPiece * kHop), 0.0f) } };
        else if (! net->run ({ in }, y, error))
            return false;
        if (y.empty() || y[0].data.size() != (std::size_t) (kPiece * kHop))
        {
            error = "BigVGAN answers in another shape.";
            return false;
        }
        // Half of the overlap is thrown away, over the other half two neighbours pass into each other.
        const int skip = kOver / 2 * kHop, fade = kOver * kHop;
        for (int i = skip; i < kPiece * kHop - skip; ++i)
        {
            const std::int64_t at = (std::int64_t) from * kHop + i;
            if (at < 0 || at >= (std::int64_t) out.size())
                continue;
            const double a = std::min (1.0, (i - skip + 0.5) / fade), b = std::min (1.0, (kPiece * kHop - skip - i - 0.5) / fade);
            const auto w = (float) ((from < 0 ? 1.0 : a) * b);
            out[(std::size_t) at] += w * y[0].data[(std::size_t) i];
            weight[(std::size_t) at] += w;
        }
        if (progress && ! progress (std::min (1.0, (double) (from + kPiece) / mel.frames)))
        {
            error = "Stopped.";
            return false;
        }
    }
    for (std::size_t i = 0; i < out.size(); ++i)
        out[i] /= std::max (weight[i], 1.0e-6f);
    return true;
}
} // namespace zygote::large
