#include "Large/Rvc/Rvc.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <numbers>
#include <numeric>

namespace zygote::large
{
namespace
{
constexpr int kHop = 160;

bool isFile (const std::filesystem::path& p)
{
    std::error_code ec;
    return std::filesystem::exists (p, ec);
}

/** Chance, or what stands in for it when two programs are held against each other. */
struct Noise
{
    explicit Noise (bool f) : formula (f) {}
    void fill (float* x, std::size_t n, float scale)
    {
        if (! formula)
            return dice.fill (x, n, scale);
        for (std::size_t i = 0; i < n; ++i)
            x[i] = scale * (float) (std::numbers::sqrt2 * std::sin (12.9898 * (double) i + 78.233 * std::sin (0.37 * (double) i)));
    }
    bool formula;
    Dice dice;
};

/** Where a long recording may be cut: the quietest places near every 38 seconds, as Applio finds them. It leaves out up to a hundredth of a second at every one of them; here nothing is lost. */
std::vector<std::size_t> cutsOf (const std::vector<float>& x, double seconds)
{
    const auto longest = (std::size_t) (seconds * 16000.0), apart = longest - 3 * 16000, around = std::min<std::size_t> (6 * 16000, longest / 5);
    std::vector<std::size_t> cuts;
    if (x.size() + kHop <= longest)
        return cuts;
    const auto n = (std::ptrdiff_t) x.size();
    const auto at = [&x, n] (std::ptrdiff_t i) { return (double) x[(std::size_t) (i < 0 ? -i : i >= n ? 2 * n - 2 - i : i)]; };
    for (std::size_t t = apart; t < x.size(); t += apart)
    {
        const auto from = (std::ptrdiff_t) (t - around), to = std::min<std::ptrdiff_t> (n, (std::ptrdiff_t) (t + around));
        double sum = 0.0, least = 1.0e30;
        for (std::ptrdiff_t i = -kHop / 2; i < kHop / 2; ++i)
            sum += at (from + i);
        std::ptrdiff_t best = from;
        for (auto i = from; i < to; ++i)
        {
            if (std::abs (sum) < least)
            {
                least = std::abs (sum);
                best = i;
            }
            sum += at (i + kHop / 2) - at (i - kHop / 2);
        }
        cuts.push_back ((std::size_t) best / kHop * kHop);
    }
    return cuts;
}
} // namespace

// ---- networks ---------------------------------------------------------------------------------------------

bool RvcNets::hasEar (const std::filesystem::path& folder, const RvcKind& kind)
{
    const bool old = kind.version == 1;
    return isFile (folder / "contentvec.weights") && isFile (folder / (old ? "contentvec_old.onnx" : "contentvec.onnx")) && (! old || isFile (folder / "contentvec_old.weights"));
}

bool RvcNets::isThere (const RvcVoice& v)
{
    for (const char* f : { "words.onnx", "words.weights", "sound.onnx", "sound.weights", "who.bin" })
        if (! isFile (v.folder / f))
            return false;
    return true;
}

bool RvcNets::who (int speaker, std::vector<float>& row, std::string& error) const
{
    constexpr std::size_t kNumbers = 256;
    row.assign (kNumbers, 0.0f);
    std::ifstream in (voice.folder / "who.bin", std::ios::binary);
    in.seekg ((std::streamoff) (std::clamp (speaker, 0, std::max (0, voice.kind.speakers - 1)) * (int) (kNumbers * sizeof (float))));
    in.read (reinterpret_cast<char*> (row.data()), (std::streamsize) (kNumbers * sizeof (float)));
    if (in)
        return true;
    error = "The voice does not tell who speaks. Add it again.";
    return false;
}

std::unique_ptr<Network> RvcNets::open (const std::filesystem::path& folder, const char* name, const char* light, std::vector<std::pair<std::string, std::int64_t>> sizes, std::string& error)
{
    const auto card = folder / light;
    return nets.open (nets.where().card >= 0 && light[0] != 0 && isFile (card) ? card : folder / name, std::move (sizes), error);
}

std::unique_ptr<Network> RvcNets::openEar (std::int64_t samples, bool live, std::string& error)
{
    if (! hasEar (voice.ear, voice.kind))
    {
        error = "The network that hears what is said is not installed: ContentVec, or the one that this voice was trained with.";
        return nullptr;
    }
    const bool old = voice.kind.version == 1;
    return open (voice.ear, old ? "contentvec_old.onnx" : "contentvec.onnx", ! live ? "" : old ? "contentvec_old.live.card.onnx" : "contentvec.live.card.onnx", { { "samples", samples } }, error);
}

std::unique_ptr<Network> RvcNets::openWords (int frames, bool live, std::string& error) { return open (voice.folder, "words.onnx", live ? "words.card.onnx" : "", { { "frames", frames } }, error); }

std::unique_ptr<Network> RvcNets::openSound (int frames, bool live, std::string& error)
{
    std::vector<std::pair<std::string, std::int64_t>> sizes { { "frames", frames } };
    if (voice.kind.pitch())
        sizes.emplace_back ("samples", (std::int64_t) frames * voice.kind.hop());
    if (voice.kind.make == RvcKind::Make::Refine)
    {
        std::int64_t length = frames;
        int stage = 0;
        for (const int u : voice.kind.rates())
            sizes.emplace_back ("grains" + std::to_string (stage++), (length *= u) + kGrainMore);
    }
    return open (voice.folder, "sound.onnx", live ? "sound.card.onnx" : "", std::move (sizes), error);
}

bool RvcNets::hear (Network& ear, const std::vector<float>& x, std::vector<float>& rows, std::string& error) const
{
    std::vector<Array> y;
    if (! ear.run ({ { { 1, (std::int64_t) x.size() }, x } }, y, error))
        return false;
    const auto width = (std::size_t) voice.kind.width();
    const bool old = voice.kind.version == 1; // what version 1 hears stands beside what Applio took for it: 256 numbers of the ninth layer, 256 of the last one
    if (y.empty() || y[0].shape.size() != 3 || y[0].shape[2] != (old ? 512 : 768) || y[0].shape[1] < 1)
    {
        error = "The network that hears what is said answers in another shape.";
        return false;
    }
    if (! old)
    {
        rows = std::move (y[0].data);
        return true;
    }
    const auto count = (std::size_t) y[0].shape[1];
    rows.resize (count * width);
    for (std::size_t t = 0; t < count; ++t)
        std::copy_n (y[0].data.begin() + (std::ptrdiff_t) (t * 512 + (voice.kind.lastLayer ? 256 : 0)), width, rows.begin() + (std::ptrdiff_t) (t * width));
    return true;
}

// ---- a whole recording ------------------------------------------------------------------------------------

bool convertWithRvc (LargeNets& nets, const RvcVoice& voice, std::vector<float> x, const RvcSettings& s, std::vector<float>& out, const Progress& progress, std::string& error)
{
    const auto going = [&] (double from, double to) { return [&progress, from, to] (double p) { return progress == nullptr || progress (from + (to - from) * p); }; };
    const auto stopped = [&error] { error = "Stopped."; return false; };
    const auto& kind = voice.kind;
    RvcNets own (nets, voice);
    if (! RvcNets::isThere (voice))
        return error = "This voice is not whole. Add it again.", false;
    std::vector<float> who;
    if (! own.who (s.speaker, who, error))
        return false;
    std::unique_ptr<const RvcIndex> index;
    if (! voice.index.empty() && s.index > 0.0 && (index = RvcIndex::read (voice.index, kind.width(), error)) == nullptr)
        return false;
    const auto length = x.size();
    if (length < 400)
        return error = "The recording is too short.", false;

    // 1. The recording: its resonances if somebody wants them moved, never louder than 0.95, no rumble, a second of itself on both sides.
    if (s.formants)
        FormantShift().whole (x, s.quefrency, s.timbre);
    float loud = 0.0f;
    for (const float v : x)
        loud = std::max (loud, std::abs (v));
    if (loud > 0.95f)
        for (auto& v : x)
            v *= 0.95f / loud;
    withoutRumble (x);
    const auto original = x;
    const auto cuts = cutsOf (x, std::max (10.0, s.longest));
    constexpr std::size_t kPad = 16000;
    const auto count = (length + kHop - 1) / kHop * kHop; // whole frames
    std::vector<float> padded (count + 2 * kPad);
    for (std::size_t i = 0; i < padded.size(); ++i)
    {
        const auto period = (std::ptrdiff_t) (2 * (length - 1));
        auto k = ((std::ptrdiff_t) i - (std::ptrdiff_t) kPad) % period;
        k = k < 0 ? k + period : k;
        padded[i] = x[(std::size_t) (k < (std::ptrdiff_t) length ? k : period - k)];
    }

    // 2. The pitch of all of it.
    std::vector<double> hz (padded.size() / kHop, 0.0);
    if (kind.pitch())
    {
        auto level = padded;
        for (auto& v : level)
            v = std::abs (v);
        // The quantile of 99.9 %, between two numbers as numpy has it.
        const double at = 0.999 * (double) (level.size() - 1);
        const auto k = (std::size_t) at;
        std::nth_element (level.begin(), level.begin() + (std::ptrdiff_t) k, level.end());
        const double low = level[k], high = k + 1 < level.size() ? *std::min_element (level.begin() + (std::ptrdiff_t) k + 1, level.end()) : low, scale = low + (at - (double) k) * (high - low);
        auto even = padded;
        if (scale > 0.0)
            for (auto& v : even)
                v = (float) (v / scale);
        std::vector<double> found;
        if (! pitchOf (nets, s.ear, even, s.ear == PitchEar::Rmvpe ? s.high : HighNotes::Off, s.ceiling, found, going (0.0, 0.2), error))
            return false;
        std::copy_n (found.begin(), std::min (found.size(), hz.size()), hz.begin());
        if (s.autotune)
            autotune (hz, s.strength);
        const double up = std::exp2 ((s.semitones + (s.proposed ? proposedKey (hz, s.wanted) : 0)) / 12.0);
        for (auto& f : hz)
            f *= up;
    }
    nets.forget();

    // 3. Piece by piece from quiet place to quiet place: what is said, towards the sounds of the index, and what the voice makes of it.
    Noise noise (s.formula);
    std::vector<float> made;
    const int hop = kind.hop();
    const auto width = (std::size_t) kind.width();
    std::vector<std::size_t> ends = cuts;
    ends.push_back (count);
    std::size_t from = 0;
    for (std::size_t piece = 0; piece < ends.size(); ++piece)
    {
        const auto end = ends[piece];
        if (end <= from)
            continue;
        const bool last = piece + 1 == ends.size();
        const double p0 = 0.2 + 0.8 * (double) from / (double) count, p1 = 0.2 + 0.8 * (double) end / (double) count;
        const std::vector<float> sound (padded.begin() + (std::ptrdiff_t) from, padded.begin() + (std::ptrdiff_t) std::min (padded.size(), end + 2 * kPad + (last ? 0 : (std::size_t) kHop)));
        const int frames = (int) ((end - from + 2 * kPad) / kHop);
        std::vector<float> rows;
        {
            const auto ear = own.openEar ((std::int64_t) sound.size(), false, error);
            if (ear == nullptr || ! own.hear (*ear, sound, rows, error))
                return false;
        }
        if (! going (p0, p1) (0.35))
            return stopped();
        const auto kept = rows;
        const auto heard = rows.size() / width;
        if (index != nullptr)
            for (std::size_t t = 0; t < heard; ++t)
            {
                index->lean (rows.data() + t * width, (float) s.index);
                if (t % 256 == 0 && ! going (p0, p1) (0.35 + 0.1 * (double) t / (double) heard))
                    return stopped();
            }
        std::vector<Array> in { { { 1, frames, (std::int64_t) width }, std::vector<float> ((std::size_t) frames * width) } }, told;
        const double* f = hz.data() + from / kHop;
        for (int t = 0; t < frames; ++t)
        {
            const auto k = std::min ((std::size_t) (t / 2), heard - 1) * width; // the last ones once more, where the network has not listened to the end
            const auto share = kind.pitch() && s.protect < 0.5 && f[t] < 1.0 ? (float) s.protect : 1.0f;
            for (std::size_t c = 0; c < width; ++c)
                in[0].data[(std::size_t) t * width + c] = kept[k + c] + share * (rows[k + c] - kept[k + c]);
        }
        if (kind.pitch())
        {
            in.push_back ({ { 1, frames }, std::vector<float> ((std::size_t) frames) });
            std::transform (f, f + frames, in[1].data.begin(), stepOf);
        }
        {
            const auto words = own.openWords (frames, false, error);
            if (words == nullptr || ! words->run (in, told, error))
                return false;
        }
        constexpr std::size_t kInner = 192;
        const auto T = (std::size_t) frames;
        if (told.empty() || told[0].data.size() != 2 * kInner * T)
            return error = "The voice answers in another shape.", false;
        if (! going (p0, p1) (0.5))
            return stopped();
        std::vector<float> z (kInner * T), byFrames (z.size());
        noise.fill (byFrames.data(), byFrames.size(), 0.66666f);
        for (std::size_t t = 0; t < T; ++t)
            for (std::size_t c = 0; c < kInner; ++c)
                z[c * T + t] = byFrames[t * kInner + c];
        for (std::size_t i = 0; i < z.size(); ++i)
            z[i] = told[0].data[i] + std::exp (told[0].data[z.size() + i]) * z[i];
        std::vector<float> source;
        RvcSource swing;
        if (kind.pitch())
        {
            swing.prepare (kind.make == RvcKind::Make::Mrf ? RvcSource::Kind::Harmonics : kind.make == RvcKind::Make::Refine ? RvcSource::Kind::Gliding : RvcSource::Kind::Sine, kind.rate(), hop);
            std::vector<float> grain ((std::size_t) swing.rows() * T * (std::size_t) hop);
            noise.fill (grain.data(), grain.size(), 1.0f);
            double phase = 0.0;
            swing.make (f, frames, f[0], f[frames - 1], grain.data(), phase, source);
        }
        std::vector<std::vector<float>> grains;
        std::vector<std::size_t> lengths;
        if (kind.make == RvcKind::Make::Refine)
        {
            std::size_t n = 1;
            for (const int u : kind.rates())
            {
                lengths.push_back (n *= (std::size_t) u);
                auto& g = grains.emplace_back ((std::size_t) RvcNets::kGrainRows * (n * T + (std::size_t) RvcNets::kGrainMore));
                noise.fill (g.data(), g.size(), 1.0f);
            }
        }
        // The generator hears no further than a third of a second (RefineGAN: a second), so it can work on twelve seconds at a time without any difference.
        const int kOver = kind.make == RvcKind::Make::Refine ? 120 : 40, kPiece = std::min (1200, frames + 2 * kOver);
        const auto net = own.openSound (kPiece, false, error);
        if (net == nullptr)
            return false;
        std::vector<float> y (T * (std::size_t) hop, 0.0f);
        for (int start = -kOver; start + kOver < frames; start += kPiece - 2 * kOver)
        {
            const auto P = (std::size_t) kPiece;
            const auto inside = [frames, start] (std::size_t t) { return start + (int) t >= 0 && start + (int) t < frames; };
            std::vector<Array> given { { { 1, (std::int64_t) kInner, kPiece }, std::vector<float> (kInner * P, 0.0f) }, { { 1, 256 }, who } }, answer;
            for (std::size_t c = 0; c < kInner; ++c)
                for (std::size_t t = 0; t < P; ++t)
                    if (inside (t))
                        given[0].data[c * P + t] = z[c * T + (std::size_t) (start + (int) t)];
            const auto cut = [&] (const std::vector<float>& a, std::size_t rows_, std::size_t each, std::size_t more) {
                const auto wide = each * T + more, narrow = each * P + more;
                Array o { { 1, (std::int64_t) rows_, (std::int64_t) narrow }, std::vector<float> (rows_ * narrow, 0.0f) };
                const auto shift = (std::ptrdiff_t) start * (std::ptrdiff_t) each;
                for (std::size_t r = 0; r < rows_; ++r)
                    for (auto i = std::max<std::ptrdiff_t> (0, -shift); i < (std::ptrdiff_t) narrow && i + shift < (std::ptrdiff_t) wide; ++i)
                        o.data[r * narrow + (std::size_t) i] = a[r * wide + (std::size_t) (i + shift)];
                return o;
            };
            if (kind.pitch())
                given.push_back (cut (source, (std::size_t) swing.rows(), (std::size_t) hop, 0));
            for (std::size_t g = 0; g < grains.size(); ++g)
                given.push_back (cut (grains[g], (std::size_t) RvcNets::kGrainRows, lengths[g], (std::size_t) RvcNets::kGrainMore));
            if (! net->run (given, answer, error))
                return false;
            if (answer.empty() || answer[0].data.size() != P * (std::size_t) hop)
                return error = "The voice answers in another shape.", false;
            for (int t = kOver; t < kPiece - kOver; ++t)
                if (inside ((std::size_t) t))
                    std::copy_n (answer[0].data.begin() + (std::ptrdiff_t) t * hop, hop, y.begin() + (std::ptrdiff_t) (start + t) * hop);
            if (! going (p0, p1) (0.5 + 0.5 * std::min (1.0, (double) (start + kPiece) / frames)))
                return stopped();
        }
        const auto skip = (std::ptrdiff_t) (kPad / kHop) * hop;
        made.insert (made.end(), y.begin() + skip, y.end() - skip);
        from = end;
    }
    made.resize ((std::size_t) ((double) length * kind.rate() / 16000.0), 0.0f);

    // 4. The loudness, and never above 0.99.
    withLoudnessOf (original, 16000.0, made, kind.rate(), s.envelope);
    loud = 0.0f;
    for (const float v : made)
    {
        if (! std::isfinite (v))
            return error = "The voice has answered with something that is no sound.", false;
        loud = std::max (loud, std::abs (v));
    }
    if (loud > 0.99f)
        for (auto& v : made)
            v *= 0.99f / loud;
    out = std::move (made);
    return true;
}
} // namespace zygote::large
