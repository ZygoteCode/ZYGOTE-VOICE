#include "Large/Rvc.h"

#include "Weights/TensorFile.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <random>

namespace zygote::large
{
std::optional<RvcKind> RvcKind::of (const std::filesystem::path& path, std::string& error)
{
    const auto file = weights::TensorFile::open (weights::fromFile (path), error);
    if (file == nullptr)
        return std::nullopt;
    const auto* phone = file->find ("weight.enc_p.emb_phone.weight");
    if (phone == nullptr || file->find ("weight.emb_g.weight") == nullptr)
    {
        error = "This is no finished voice of RVC or Applio. The file wanted is the small one of about 55 MB, not a G_ or D_ checkpoint of the training.";
        return std::nullopt;
    }
    if (phone->count() != 192u * 768u)
    {
        error = "This voice was trained with RVC version 1. Only version 2 is supported.";
        return std::nullopt;
    }
    const auto *up = file->find ("weight.dec.ups.0.weight_v"), *next = file->find ("weight.dec.ups.1.weight_v");
    if (file->find ("weight.enc_p.emb_pitch.weight") == nullptr || up == nullptr || next == nullptr || up->shape.size() != 3 || next->shape.size() != 3 || file->find ("weight.dec.m_source.l_linear.weight") == nullptr)
    {
        error = "This voice has another generator (without pitch, RefineGAN or MRF). Only the usual one, HiFi-GAN with pitch, is supported.";
        return std::nullopt;
    }
    const auto a = up->shape[2], b = next->shape[2];
    if (a == 20 && b == 16)
        return RvcKind { "rvc32", 32000 };
    if (a == 16 && b == 16)
        return RvcKind { "rvc40", 40000 };
    if (a == 24 && b == 20)
        return RvcKind { "rvc48", 48000 };
    error = "This voice was trained at a sampling rate that is not supported (32, 40 and 48 kHz are).";
    return std::nullopt;
}

std::unique_ptr<const RvcIndex> RvcIndex::read (const std::filesystem::path& path, std::string& error)
{
    std::ifstream in (path, std::ios::binary);
    std::error_code ec;
    const auto whole = std::filesystem::file_size (path, ec);
    const auto wrong = [&] { error = "This is no index of RVC or Applio (faiss, IVF with flat vectors of 768 numbers)."; return nullptr; };
    if (! in || ec || whole < 100)
        return wrong();
    std::uint64_t left = whole;
    const auto get = [&] (auto& v) {
        in.read (reinterpret_cast<char*> (&v), sizeof (v));
        left -= std::min<std::uint64_t> (left, sizeof (v));
        return (bool) in;
    };
    const auto floats = [&] (std::vector<float>& v, std::uint64_t n) {
        if (n * 4 > left)
            return false;
        const auto was = v.size();
        v.resize (was + n);
        in.read (reinterpret_cast<char*> (v.data() + was), (std::streamsize) (n * 4));
        left -= n * 4;
        return (bool) in;
    };
    const auto word = [] (const char* s) { return (std::uint32_t) (std::uint8_t) s[0] | (std::uint32_t) (std::uint8_t) s[1] << 8 | (std::uint32_t) (std::uint8_t) s[2] << 16 | (std::uint32_t) (std::uint8_t) s[3] << 24; };
    const auto header = [&] (std::int64_t& count) { // size of a vector, how many, two numbers of old times, trained, distance
        std::int32_t d = 0, metric = 0;
        std::int64_t dummy = 0;
        std::uint8_t trained = 0;
        return get (d) && get (count) && get (dummy) && get (dummy) && get (trained) && get (metric) && d == (std::int32_t) kWidth && metric == 1 && count >= 0;
    };
    auto index = std::make_unique<RvcIndex>();
    std::uint32_t what = 0;
    std::int64_t all = 0, coarse = 0;
    std::uint64_t lists = 0, probes = 0, numbers = 0;
    if (! get (what) || what != word ("IwFl") || ! header (all) || ! get (lists) || ! get (probes) || lists < 1 || lists > (1u << 20) || probes < 1)
        return wrong();
    if (! get (what) || what != word ("IxF2") || ! header (coarse) || ! get (numbers) || (std::uint64_t) coarse != lists || numbers != lists * kWidth || ! floats (index->centres, numbers))
        return wrong();
    std::uint8_t map = 0;
    std::uint64_t mapped = 0;
    if (! get (map) || ! get (mapped) || map > 1 || mapped * 8 > left) // a table that says where a vector went: nobody asks
        return wrong();
    in.seekg ((std::streamoff) (mapped * 8), std::ios::cur);
    left -= mapped * 8;
    std::uint64_t again = 0, bytes = 0, count = 0;
    std::uint32_t form = 0;
    if (! get (what) || what != word ("ilar") || ! get (again) || ! get (bytes) || again != lists || bytes != kWidth * 4 || ! get (form) || ! get (count) || count > 2 * lists || count * 8 > left)
        return wrong();
    std::vector<std::uint64_t> told ((std::size_t) count), sizes ((std::size_t) lists, 0);
    for (auto& v : told)
        if (! get (v))
            return wrong();
    if (form == word ("full") && count == lists)
        sizes = told;
    else if (form == word ("sprs") && count % 2 == 0)
    {
        for (std::size_t i = 0; i < told.size(); i += 2)
        {
            if (told[i] >= lists)
                return wrong();
            sizes[(std::size_t) told[i]] = told[i + 1];
        }
    }
    else
        return wrong();
    index->probes = (std::size_t) std::min (probes, lists);
    index->first.push_back (0);
    for (const auto n : sizes)
    {
        if (n > left / (bytes + 8) || ! floats (index->vectors, n * kWidth))
            return wrong();
        in.seekg ((std::streamoff) (n * 8), std::ios::cur); // their numbers in the training
        left -= n * 8;
        index->first.push_back (index->size());
    }
    if (index->size() != (std::size_t) all || index->size() == 0 || ! std::all_of (index->vectors.begin(), index->vectors.end(), [] (float v) { return std::isfinite (v); }))
        return wrong();
    return index;
}

void RvcIndex::lean (float* x, float share) const
{
    if (share <= 0.0f)
        return;
    const auto far = [x] (const float* y) {
        float d = 0.0f;
        for (std::size_t c = 0; c < kWidth; ++c)
            d += (x[c] - y[c]) * (x[c] - y[c]);
        return d;
    };
    // The lists whose middles are nearest, and in them the nearest sounds.
    std::vector<std::pair<float, std::size_t>> near;
    for (std::size_t l = 0; l + 1 < first.size(); ++l)
        near.emplace_back (far (centres.data() + l * kWidth), l);
    std::partial_sort (near.begin(), near.begin() + (std::ptrdiff_t) probes, near.end());
    std::vector<std::pair<float, std::size_t>> best;
    for (std::size_t p = 0; p < probes; ++p)
        for (std::size_t i = first[near[p].second]; i < first[near[p].second + 1]; ++i)
            best.emplace_back (far (vectors.data() + i * kWidth), i);
    if (best.empty())
        return;
    const auto count = std::min<std::size_t> (8, best.size());
    std::partial_sort (best.begin(), best.begin() + (std::ptrdiff_t) count, best.end());
    double sum = 0.0;
    std::array<double, 8> weight {};
    for (std::size_t k = 0; k < count; ++k)
        sum += weight[k] = 1.0 / std::pow (std::max ((double) best[k].first, 1.0e-6), 2.0);
    std::array<float, kWidth> mean {};
    for (std::size_t k = 0; k < count; ++k)
    {
        const float* y = vectors.data() + best[k].second * kWidth;
        const auto w = (float) (weight[k] / sum);
        for (std::size_t c = 0; c < kWidth; ++c)
            mean[c] += w * y[c];
    }
    for (std::size_t c = 0; c < kWidth; ++c)
        x[c] += share * (mean[c] - x[c]);
}

bool convertWithRvc (LargeNets& nets, const std::filesystem::path& folder, const RvcKind& kind, const RvcIndex* index, std::vector<float> x, const RvcSettings& s, std::vector<float>& out, const Progress& progress, std::string& error)
{
    const auto going = [&] (double from, double to) { return [&progress, from, to] (double p) { return progress == nullptr || progress (from + (to - from) * p); }; };
    // Rumble below 48 Hz goes, forwards and backwards so that nothing moves in time; and half a second of silence on both sides.
    constexpr int kSilence = 8000;
    x.insert (x.begin(), kSilence, 0.0f);
    x.insert (x.end(), kSilence, 0.0f);
    const double w = 2.0 * 3.14159265358979323846 * 48.0 / 16000.0, alpha = std::sin (w) / std::sqrt (2.0), c = std::cos (w), a0 = 1.0 + alpha;
    for (int pass = 0; pass < 4; ++pass)
    {
        double z1 = 0.0, z2 = 0.0;
        for (auto& v : x)
        {
            const double in = v, y = 0.5 * (1.0 + c) / a0 * in + z1;
            z1 = -(1.0 + c) / a0 * in + 2.0 * c / a0 * y + z2;
            z2 = 0.5 * (1.0 + c) / a0 * in - (1.0 - alpha) / a0 * y;
            v = (float) y;
        }
        std::reverse (x.begin(), x.end());
    }
    std::vector<voice::PitchHint> hints;
    std::vector<float> phones;
    if (! nets.pitch (x, hints, going (0.0, 0.15), error) || ! nets.phones (x, phones, going (0.15, 0.45), error))
        return false;
    constexpr std::size_t kWidth = RvcIndex::kWidth;
    const auto frames = (int) std::min ({ x.size() / 160, 2 * (phones.size() / kWidth), hints.size() });
    const int hop = kind.rate / 100;
    std::vector<double> hz ((std::size_t) frames);
    for (int t = 0; t < frames; ++t)
        hz[(std::size_t) t] = hints[(std::size_t) t].hz > 0.0f ? hints[(std::size_t) t].hz * std::exp2 (s.semitones / 12.0) : 0.0;
    // Towards the sounds of the training; where nobody sings only a part of the way, or consonants smear.
    const auto kept = phones;
    if (index != nullptr && s.neighbours > 0.0)
        for (std::size_t k = 0; k < phones.size() / kWidth; ++k)
        {
            index->lean (phones.data() + k * kWidth, (float) s.neighbours);
            if (k % 256 == 0 && ! going (0.45, 0.55) ((double) k * kWidth / (double) phones.size()))
            {
                error = "Stopped.";
                return false;
            }
        }
    const auto mel = [] (double f) { return 1127.0 * std::log (1.0 + f / 700.0); };
    const double low = mel (50.0), high = mel (1100.0);
    std::mt19937 rng (1234);
    std::normal_distribution<float> normal;
    std::vector<float> noise ((std::size_t) frames * 192), source ((std::size_t) frames * (std::size_t) hop);
    for (auto& v : noise)
        v = 0.66666f * normal (rng);
    double phase = 0.0;
    for (int t = 0; t < frames; ++t)
    {
        const double f = hz[(std::size_t) t] / kind.rate;
        for (int i = 0; i < hop; ++i)
        {
            const float n = normal (rng);
            source[(std::size_t) (t * hop + i)] = f > 0.0 ? 0.1f * (float) std::sin (2.0 * 3.14159265358979323846 * (phase + f * (i + 1))) + 0.003f * n : 0.1f / 3.0f * n;
        }
        phase += f * hop;
        phase -= std::floor (phase);
    }

    constexpr int kPiece = 1200, kOver = 80; // 12 s
    const auto net = nets.open (folder / (kind.graph + ".onnx"), { { "frames", kPiece }, { "samples", (std::int64_t) kPiece * hop } }, error);
    if (net == nullptr)
        return false;
    std::vector<float> y ((std::size_t) frames * (std::size_t) hop, 0.0f), weight (y.size(), 0.0f);
    std::vector<Array> in { { { 1, kPiece, (std::int64_t) kWidth }, std::vector<float> (kPiece * kWidth) }, { { 1, kPiece }, std::vector<float> (kPiece) },
                            { { 1, 192, kPiece }, std::vector<float> (192 * kPiece) }, { { 1, 1, (std::int64_t) kPiece * hop }, std::vector<float> ((std::size_t) (kPiece * hop)) } },
        answer;
    for (int from = 0; from < frames; from += kPiece - 2 * kOver)
    {
        const int start = from - kOver;
        for (int t = 0; t < kPiece; ++t)
        {
            const bool there = start + t >= 0 && start + t < frames;
            const auto k = (std::size_t) std::clamp (start + t, 0, frames - 1);
            const double f = there ? hz[k] : 0.0;
            in[1].data[(std::size_t) t] = f > 0.0 ? (float) std::clamp (std::round ((mel (f) - low) * 254.0 / (high - low) + 1.0), 1.0, 255.0) : 1.0f;
            const auto protect = f > 0.0 || s.protect >= 0.5 ? 1.0f : (float) s.protect;
            const float *moved = phones.data() + k / 2 * kWidth, *was = kept.data() + k / 2 * kWidth;
            for (std::size_t c2 = 0; c2 < kWidth; ++c2)
                in[0].data[(std::size_t) t * kWidth + c2] = was[c2] + protect * (moved[c2] - was[c2]);
            for (int c2 = 0; c2 < 192; ++c2)
                in[2].data[(std::size_t) (c2 * kPiece + t)] = there ? noise[k * 192 + (std::size_t) c2] : 0.0f;
            for (int i = 0; i < hop; ++i)
                in[3].data[(std::size_t) (t * hop + i)] = there ? source[k * (std::size_t) hop + (std::size_t) i] : 0.0f;
        }
        if (! net->run (in, answer, error))
            return false;
        if (answer.empty() || answer[0].data.size() != (std::size_t) (kPiece * hop))
        {
            error = "The voice answers in another shape.";
            return false;
        }
        // Half of the overlap is thrown away, over the other half two neighbours pass into each other.
        const int skip = kOver / 2 * hop, fade = kOver * hop;
        for (int i = skip; i < kPiece * hop - skip; ++i)
        {
            const std::int64_t at = (std::int64_t) start * hop + i;
            if (at < 0 || at >= (std::int64_t) y.size() || ! std::isfinite (answer[0].data[(std::size_t) i]))
                continue;
            const double a = std::min (1.0, (i - skip + 0.5) / fade), b = std::min (1.0, (kPiece * hop - skip - i - 0.5) / fade);
            const auto g = (float) ((from == 0 ? 1.0 : a) * b);
            y[(std::size_t) at] += g * answer[0].data[(std::size_t) i];
            weight[(std::size_t) at] += g;
        }
        if (! going (0.55, 1.0) (std::min (1.0, (double) (from + kPiece) / frames)))
        {
            error = "Stopped.";
            return false;
        }
    }
    const auto skip = (std::size_t) (kSilence / 160 * hop), length = (std::size_t) ((double) (x.size() - 2 * kSilence) * kind.rate / 16000.0);
    out.assign (length, 0.0f);
    for (std::size_t i = 0; i < length && i + skip < y.size(); ++i)
        out[i] = y[i + skip] / std::max (weight[i + skip], 1.0e-6f);
    return true;
}
} // namespace zygote::large
