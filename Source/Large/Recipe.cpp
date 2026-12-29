#include "Large/Recipe.h"

#include "Large/Sha256.h"
#include "Weights/TensorFile.h"

#include <algorithm>
#include <bit>
#include <charconv>
#include <cmath>
#include <fstream>
#include <numeric>

namespace zygote::large
{
namespace
{
constexpr std::string_view kFirstLine = "zygote weights 1";
constexpr std::uint64_t kLargest = std::uint64_t { 4 } << 30;

std::vector<std::string_view> split (std::string_view s, char by)
{
    std::vector<std::string_view> out;
    for (;;)
    {
        const auto p = s.find (by);
        out.push_back (s.substr (0, p));
        if (p == std::string_view::npos)
            return out;
        s.remove_prefix (p + 1);
    }
}

template <typename T>
bool number (std::string_view s, T& to)
{
    const auto r = std::from_chars (s.data(), s.data() + s.size(), to);
    return r.ec == std::errc {} && r.ptr == s.data() + s.size();
}

bool shape (std::string_view s, std::vector<std::int64_t>& to)
{
    for (const auto part : split (s, ' '))
        if (std::int64_t n = 0; number (part, n) && n > 0 && n < (1 << 28))
            to.push_back (n);
        else
            return false;
    return true;
}
} // namespace

std::uint16_t halfOf (float v) noexcept
{
    auto u = std::bit_cast<std::uint32_t> (v);
    const auto sign = (std::uint16_t) ((u >> 16) & 0x8000u);
    u &= 0x7fffffffu;
    if (u >= 0x477ff000u) // too large, or no number at all
        return (std::uint16_t) (sign | 0x7c00u | (u > 0x7f800000u ? 0x200u : 0u));
    if (u < 0x38800000u) // so small that the exponent has run out: one half has steps of just that size
        return (std::uint16_t) (sign | (std::bit_cast<std::uint32_t> (std::bit_cast<float> (u) + 0.5f) - 0x3f000000u));
    u -= 0x38000000u;
    return (std::uint16_t) (sign | ((u + 0x0fffu + ((u >> 13) & 1u)) >> 13));
}

std::optional<Recipe> Recipe::read (std::string name, std::string_view text)
{
    Recipe r;
    r.name = std::move (name);
    bool first = true;
    for (auto line : split (text, '\n'))
    {
        if (! line.empty() && line.back() == '\r')
            line.remove_suffix (1);
        if (first && line != kFirstLine)
            return std::nullopt;
        if (std::exchange (first, false) || line.empty())
            continue;
        const auto w = split (line, '\t');
        const auto key = w.front();
        bool good = w.size() == 2;
        if (key == "file" && good) r.file = w[1];
        else if (key == "page" && good) r.page = w[1];
        else if (key == "url" && good) r.url = w[1];
        else if (key == "sha256" && good) r.sha256 = w[1];
        else if (key == "licence" && good) r.licence = w[1];
        else if (key == "bytes" && good) good = number (w[1], r.bytes);
        else if (key == "size" && good) good = number (w[1], r.size) && r.size <= kLargest;
        else if (key == "output") good = w.size() == 3 && shape (w[2], r.output);
        else if (key == "input") good = w.size() == 3 && shape (w[2], r.inputs.emplace_back());
        else if (key == "copy" || key == "norm" || key == "first" || key == "half")
        {
            const bool norm = key == "norm";
            Piece p;
            p.part = key == "first";
            p.half = key == "half";
            good = w.size() == (norm ? 6u : 4u) && number (w[1], p.at) && number (w[2], p.count) && p.at % 4 == 0 && p.at <= r.size && p.count <= (r.size - p.at) / (p.half ? 2u : 4u);
            if (good && norm)
                good = number (w[3], p.axis) && p.axis >= 0;
            if (good)
            {
                p.tensor = w[norm ? 4 : 3];
                if (norm)
                    p.length = w[5];
                r.pieces.push_back (std::move (p));
            }
        }
        else
            good = false;
        if (! good)
            return std::nullopt;
    }
    if (r.pieces.empty() || r.sha256.size() != 64 || r.file.empty() || r.bytes == 0)
        return std::nullopt;
    return r;
}

bool install (const Recipe& recipe, const std::filesystem::path& official, const std::filesystem::path& weights, const Progress& progress, std::string& error)
{
    const auto going = [&] (double x) { return progress == nullptr || progress (x); };
    const auto stopped = [&] { error = "Stopped."; return false; };
    std::error_code ec;
    if (std::filesystem::file_size (official, ec) != recipe.bytes || ec)
    {
        error = recipe.file + " has not the size of the official file.";
        return false;
    }
    {
        std::ifstream in (official, std::ios::binary);
        std::vector<char> piece (1 << 22);
        Sha256 sha;
        std::uint64_t done = 0;
        while (in)
        {
            in.read (piece.data(), (std::streamsize) piece.size());
            sha.add (piece.data(), (std::size_t) in.gcount());
            done += (std::uint64_t) in.gcount();
            if (! going (0.5 * (double) done / (double) recipe.bytes))
                return stopped();
        }
        if (done != recipe.bytes || sha.finish() != recipe.sha256)
        {
            error = recipe.file + " is not the official file: its fingerprint is another one.";
            return false;
        }
    }
    return layDown (recipe, official, weights, [&] (double x) { return going (0.5 + 0.5 * x); }, error);
}

bool layDown (const Recipe& recipe, const std::filesystem::path& given, const std::filesystem::path& weights, const Progress& progress, std::string& error)
{
    const auto going = [&] (double x) { return progress == nullptr || progress (x); };
    const auto stopped = [&] { error = "Stopped."; return false; };
    std::error_code ec;
    const auto file = weights::TensorFile::open (weights::fromFile (given), error);
    if (file == nullptr)
        return false;
    auto part = weights;
    part += ".part";
    const auto written = [&] {
        std::ofstream out (part, std::ios::binary | std::ios::trunc);
        std::vector<float> a, length;
        std::vector<std::uint16_t> small;
        std::uint64_t at = 0;
        const std::vector<char> nothing (1 << 16, 0);
        const auto fill = [&] (std::uint64_t to) {
            while (out && at < to)
            {
                const auto n = std::min<std::uint64_t> (to - at, nothing.size());
                out.write (nothing.data(), (std::streamsize) n);
                at += n;
            }
        };
        for (const auto& p : recipe.pieces)
        {
            const auto* t = file->find (p.tensor);
            if (t == nullptr || (p.part ? t->count() < p.count : t->count() != p.count) || p.at < at || ! file->read (*t, a) || a.size() < p.count)
            {
                error = "The file has no tensor \"" + p.tensor + "\" of the expected size.";
                return false;
            }
            a.resize (p.count);
            if (p.axis >= 0)
            {
                const auto* g = file->find (p.length);
                if (g == nullptr || (std::size_t) p.axis >= t->shape.size() || g->count() != (std::uint64_t) t->shape[(std::size_t) p.axis] || ! file->read (*g, length))
                {
                    error = "The file has no tensor \"" + p.length + "\" of the expected size.";
                    return false;
                }
                const auto rows = (std::size_t) t->shape[(std::size_t) p.axis];
                const auto step = (std::size_t) std::accumulate (t->shape.begin() + p.axis + 1, t->shape.end(), std::int64_t { 1 }, std::multiplies<>());
                std::vector<double> sum (rows, 0.0);
                for (std::size_t i = 0; i < a.size(); ++i)
                    sum[i / step % rows] += (double) a[i] * a[i];
                for (std::size_t r = 0; r < rows; ++r)
                    length[r] = sum[r] > 0.0 ? (float) (length[r] / std::sqrt (sum[r])) : 0.0f;
                for (std::size_t i = 0; i < a.size(); ++i)
                    a[i] *= length[i / step % rows];
            }
            fill (p.at);
            if (p.half)
            {
                small.resize (a.size());
                std::transform (a.begin(), a.end(), small.begin(), halfOf);
                out.write (reinterpret_cast<const char*> (small.data()), (std::streamsize) (small.size() * sizeof (std::uint16_t)));
                at += small.size() * sizeof (std::uint16_t);
            }
            else
            {
                out.write (reinterpret_cast<const char*> (a.data()), (std::streamsize) (a.size() * sizeof (float)));
                at += a.size() * sizeof (float);
            }
            if (! going ((double) at / (double) recipe.size))
                return stopped();
        }
        fill (recipe.size);
        out.close();
        if (! out)
            error = "The disk did not take all the numbers.";
        return ! out.fail();
    }();
    if (written)
    {
        std::filesystem::rename (part, weights, ec);
        if (! ec)
            return true;
        error = "The finished file could not be put in its place.";
    }
    std::filesystem::remove (part, ec);
    return false;
}

bool check (Network& network, const Recipe& recipe, std::span<const float> numbers, Distance& far, std::string& error)
{
    const auto count = [] (const std::vector<std::int64_t>& s) { return (std::size_t) std::accumulate (s.begin(), s.end(), std::int64_t { 1 }, std::multiplies<>()); };
    std::vector<Array> given;
    std::size_t in = 0;
    const std::size_t out = recipe.output.empty() ? 0 : count (recipe.output);
    for (const auto& s : recipe.inputs)
        if (const auto n = count (s); in + n <= numbers.size())
        {
            given.push_back ({ s, { numbers.begin() + (std::ptrdiff_t) in, numbers.begin() + (std::ptrdiff_t) (in + n) } });
            in += n;
        }
    if (given.empty() || given.size() != recipe.inputs.size() || out == 0 || numbers.size() != in + out)
    {
        error = "The check of " + recipe.name + " is damaged.";
        return false;
    }
    std::vector<Array> answers;
    if (! network.run (given, answers, error))
        return false;
    if (answers.empty() || answers[0].data.size() < out)
    {
        error = recipe.name + " answers in another shape.";
        return false;
    }
    far = {};
    double off = 0.0, all = 0.0;
    bool numbersOnly = true;
    for (std::size_t i = 0; i < out; ++i)
    {
        const double want = numbers[in + i], got = answers[0].data[i], d = got - want;
        numbersOnly = numbersOnly && std::isfinite (got);
        far.worst = std::max (far.worst, std::abs (d));
        far.loudest = std::max (far.loudest, std::abs (want));
        off += d * d;
        all += want * want;
    }
    far.share = std::sqrt (off / std::max (all, 1.0e-30));
    if (! numbersOnly)
        far.worst = far.share = 1.0e9;
    return true;
}
} // namespace zygote::large
