#include "Large/Rvc/RvcVoice.h"

#include "DSP/Core/Kernels.h"
#include "Weights/TensorFile.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <numeric>
#include <sstream>
#include <tuple>

namespace zygote::large
{
namespace
{
struct Stages
{
    const char* name;
    int rate;
    std::vector<int> rates, kernels;
};
const std::vector<Stages>& allStages()
{
    static const std::vector<Stages> all { { "24", 24000, { 10, 6, 2, 2 }, { 20, 12, 4, 4 } }, { "32", 32000, { 10, 8, 2, 2 }, { 20, 16, 4, 4 } }, { "40", 40000, { 10, 10, 2, 2 }, { 16, 16, 4, 4 } },
                                           { "48", 48000, { 12, 10, 2, 2 }, { 24, 20, 4, 4 } }, { "32a", 32000, { 10, 4, 2, 2, 2 }, { 16, 16, 4, 4, 4 } }, { "48a", 48000, { 10, 6, 2, 2, 2 }, { 16, 16, 4, 4, 4 } } };
    return all;
}
const Stages* stagesOf (const std::string& name)
{
    const auto& all = allStages();
    const auto i = std::find_if (all.begin(), all.end(), [&name] (const Stages& s) { return name == s.name; });
    return i == all.end() ? nullptr : &*i;
}

std::optional<double> numberOf (const weights::TensorFile& f, const std::string& name)
{
    const auto* n = f.note (name);
    if (n == nullptr)
        return std::nullopt;
    if (const auto* i = std::get_if<std::int64_t> (&n->value))
        return (double) *i;
    if (const auto* d = std::get_if<double> (&n->value))
        return *d;
    return std::nullopt;
}
std::string textOf (const weights::TensorFile& f, const std::string& name)
{
    const auto* n = f.note (name);
    const auto* s = n != nullptr ? std::get_if<std::string> (&n->value) : nullptr;
    return s != nullptr ? *s : std::string();
}
} // namespace

int RvcKind::rate() const noexcept
{
    const auto* s = stagesOf (stages);
    return s != nullptr ? s->rate : 0;
}
std::vector<int> RvcKind::rates() const
{
    const auto* s = stagesOf (stages);
    return s != nullptr ? s->rates : std::vector<int>();
}
const char* RvcKind::nameOf (Make m) noexcept
{
    static constexpr const char* names[] { "hifi", "plain", "mrf", "refine" };
    return names[(std::size_t) m];
}
std::optional<RvcKind::Make> RvcKind::makeOf (const std::string& name) noexcept
{
    for (const auto m : { Make::Hifi, Make::Plain, Make::Mrf, Make::Refine })
        if (name == nameOf (m))
            return m;
    return std::nullopt;
}
std::string RvcKind::words() const { return "rvc_words_" + std::to_string (width()) + (pitch() ? "_pitch" : ""); }
std::string RvcKind::sound() const { return std::string ("rvc_sound_") + nameOf (make) + "_" + stages; }
bool RvcKind::isKnown() const { return (version == 1 || version == 2) && speakers > 0 && stagesOf (stages) != nullptr && ((make != Make::Mrf && make != Make::Refine) || stages.back() != 'a'); }

std::optional<RvcKind> RvcKind::of (const std::filesystem::path& path, std::string& error)
{
    const auto file = weights::TensorFile::open (weights::fromFile (path), error);
    if (file == nullptr)
        return std::nullopt;
    const auto* phone = file->find ("weight.enc_p.emb_phone.weight");
    const auto* who = file->find ("weight.emb_g.weight");
    if (phone == nullptr || who == nullptr || who->shape.size() != 2 || who->shape[1] != 256)
    {
        error = "This is no finished voice of RVC or Applio. The file wanted is the small one of about 55 MB, not a G_ or D_ checkpoint of the training.";
        return std::nullopt;
    }
    RvcKind k;
    k.speakers = (int) who->shape[0];
    // What the numbers say counts; what the file says about itself helps only where they say nothing.
    if (phone->count() == 192u * 256u)
        k.version = 1;
    else if (phone->count() != 192u * 768u)
    {
        error = "This voice hears with a network that is not known here.";
        return std::nullopt;
    }
    const auto vocoder = textOf (*file, "vocoder");
    const bool sings = file->find ("weight.enc_p.emb_pitch.weight") != nullptr;
    std::vector<int> kernels;
    if (file->find ("weight.dec.upsample_conv_blocks.0.input_conv.weight") != nullptr)
        k.make = Make::Refine;
    else if (file->find ("weight.dec.mrfs.0.0.layers.0.conv1.weight_v") != nullptr)
        k.make = Make::Mrf;
    else if (file->find ("weight.dec.ups.0.weight_v") != nullptr && file->find ("weight.dec.resblocks.0.convs1.0.weight_v") != nullptr)
        k.make = sings && file->find ("weight.dec.m_source.l_linear.weight") != nullptr ? Make::Hifi : Make::Plain;
    else
    {
        error = "This voice has a generator that is not known here" + (vocoder.empty() ? std::string (".") : ": " + vocoder + ".");
        return std::nullopt;
    }
    if (sings != k.pitch())
    {
        error = "This file is damaged: its two halves are of different kinds.";
        return std::nullopt;
    }
    const std::string ups = k.make == Make::Mrf ? "weight.dec.upsamples." : "weight.dec.ups.";
    for (int i = 0; i < 8; ++i)
        if (const auto* u = file->find (ups + std::to_string (i) + ".weight_v"); u != nullptr && u->shape.size() == 3)
            kernels.push_back ((int) u->shape[2]);
    const auto said = numberOf (*file, "config.17"); // the sampling rate
    for (const auto& s : allStages())
    {
        bool same = k.make == Make::Refine ? std::string (s.name).back() != 'a' : s.kernels == kernels;
        if (said)
            same = same && (int) *said == s.rate;
        for (std::size_t i = 0; same && i < s.rates.size(); ++i)
            if (const auto r = numberOf (*file, "config.12." + std::to_string (i)))
                same = (int) *r == s.rates[i];
        if (same)
        {
            k.stages = s.name;
            if (! k.isKnown())
                break;
            // Version 1 as Applio trained it listens to the last layer. Only its files know when they were made.
            k.lastLayer = k.version == 1 && file->note ("model_hash") != nullptr;
            k.embedder = textOf (*file, "embedder_model");
            if (const auto e = numberOf (*file, "epoch"))
                k.about = std::to_string ((int) *e) + " epochs";
            else
                k.about = textOf (*file, "info").substr (0, 40);
            return k;
        }
    }
    error = "This voice was trained at a sampling rate, or with a generator, that is not known here (24, 32, 40 and 48 kHz are)." + (vocoder.empty() ? std::string() : " It says: " + vocoder + ".");
    return std::nullopt;
}

std::string RvcKind::text() const
{
    std::string t = "zygote voice 1\n";
    const auto line = [&t] (const char* key, std::string value) {
        std::replace_if (value.begin(), value.end(), [] (char c) { return (unsigned char) c < 32; }, ' ');
        t += std::string (key) + "\t" + value + "\n";
    };
    line ("version", std::to_string (version));
    line ("make", nameOf (make));
    line ("stages", stages);
    line ("speakers", std::to_string (speakers));
    line ("last layer", lastLayer ? "1" : "0");
    line ("embedder", embedder);
    line ("about", about);
    return t;
}

std::optional<RvcKind> RvcKind::read (const std::string& text)
{
    RvcKind k;
    std::istringstream in (text);
    std::string line;
    if (! std::getline (in, line) || line.rfind ("zygote voice 1", 0) != 0)
        return std::nullopt;
    while (std::getline (in, line))
    {
        if (! line.empty() && line.back() == '\r')
            line.pop_back();
        const auto tab = line.find ('\t');
        if (tab == std::string::npos)
            continue;
        const auto key = line.substr (0, tab), value = line.substr (tab + 1);
        const auto number = [&value] { return std::atoi (value.c_str()); };
        if (key == "version") k.version = number();
        else if (key == "stages") k.stages = value;
        else if (key == "speakers") k.speakers = number();
        else if (key == "last layer") k.lastLayer = value == "1";
        else if (key == "embedder") k.embedder = value;
        else if (key == "about") k.about = value;
        else if (key == "make")
        {
            const auto m = makeOf (value);
            if (! m)
                return std::nullopt;
            k.make = *m;
        }
    }
    return k.isKnown() ? std::optional (k) : std::nullopt;
}

// ---- a voice in its folder ---------------------------------------------------------------------------------

namespace
{
bool put (const std::filesystem::path& file, const char* data, std::size_t size)
{
    std::ofstream out (file, std::ios::binary | std::ios::trunc);
    out.write (data, (std::streamsize) size);
    out.close();
    return ! out.fail();
}
} // namespace

std::uint64_t sizeOfRvcVoice (const RvcKind& kind, const RvcPart& part)
{
    std::uint64_t all = 0;
    for (const auto& name : { kind.words(), kind.sound() })
        if (const auto r = Recipe::read (name, part (name + ".txt")))
            all += r->size;
    return all;
}

bool renewRvcGraphs (const RvcKind& kind, const std::filesystem::path& folder, const RvcPart& part)
{
    bool good = true;
    for (const auto& [name, as] : { std::pair { kind.words(), "words" }, std::pair { kind.sound(), "sound" } })
        for (const char* e : { ".onnx", ".card.onnx" })
        {
            const auto data = part (name + e);
            const auto there = folder / (std::string (as) + e);
            std::ifstream in (there, std::ios::binary);
            const std::string old { std::istreambuf_iterator<char> (in), {} };
            in.close();
            if (data.empty() || (old != data && ! put (there, data.data(), data.size())))
                good = false;
        }
    return good;
}

bool addRvcVoice (const std::filesystem::path& pth, const RvcKind& kind, const std::filesystem::path& folder, const RvcPart& part, const Progress& progress, std::string& error)
{
    std::error_code ec;
    std::filesystem::create_directories (folder, ec);
    double from = 0.0;
    for (const auto& [name, as, share] : { std::tuple { kind.words(), "words", 0.25 }, std::tuple { kind.sound(), "sound", 0.7 } })
    {
        const auto recipe = Recipe::read (name, part (name + ".txt"));
        if (! recipe)
            return error = "This build lacks the graphs for such voices.", false;
        const double start = from, wide = share;
        if (! layDown (*recipe, pth, folder / (std::string (as) + ".weights"), [&progress, start, wide] (double p) { return progress == nullptr || progress (start + wide * p); }, error))
            return false;
        from += share;
    }
    const auto file = weights::TensorFile::open (weights::fromFile (pth), error);
    const auto* who = file != nullptr ? file->find ("weight.emb_g.weight") : nullptr;
    std::vector<float> rows;
    if (who == nullptr || ! file->read (*who, rows) || rows.size() != (std::size_t) kind.speakers * 256 || ! std::all_of (rows.begin(), rows.end(), [] (float v) { return std::isfinite (v); }))
        return error = "The file does not tell who speaks.", false;
    const auto about = kind.text();
    if (! put (folder / "who.bin", reinterpret_cast<const char*> (rows.data()), rows.size() * sizeof (float)) || ! renewRvcGraphs (kind, folder, part) || ! put (folder / "kind.txt", about.data(), about.size()))
        return error = "Nothing can be written to the folder of the voice.", false;
    return progress == nullptr || progress (1.0) || (error = "Stopped.", false);
}

// ---- index ------------------------------------------------------------------------------------------------

std::unique_ptr<const RvcIndex> RvcIndex::read (const std::filesystem::path& path, int wanted, std::string& error)
{
    std::ifstream in (path, std::ios::binary);
    std::error_code ec;
    const auto whole = std::filesystem::file_size (path, ec);
    int found = 0;
    const auto wrong = [&]() -> std::unique_ptr<const RvcIndex> {
        error = found == 256 || found == 768 ? "This index belongs to a voice of version " + std::string (found == 256 ? "1" : "2") + ", the chosen voice is of the other one."
                                             : std::string ("This is no index of RVC or Applio (faiss, flat vectors of 768 or 256 numbers).");
        return nullptr;
    };
    if (! in || ec || whole < 40)
        return wrong();
    std::uint64_t left = whole;
    const auto get = [&] (auto& v) {
        in.read (reinterpret_cast<char*> (&v), sizeof (v));
        left -= std::min<std::uint64_t> (left, sizeof (v));
        return (bool) in;
    };
    const auto floats = [&] (std::vector<float>& v, std::uint64_t n) {
        if (n > left / 4)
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
        const bool there = get (d) && get (count) && get (dummy) && get (dummy) && get (trained) && get (metric);
        found = d;
        return there && d == wanted && metric == 1 && count >= 0;
    };
    auto index = std::make_unique<RvcIndex>();
    index->width = (std::size_t) wanted;
    const auto wide = (std::uint64_t) wanted;
    const auto finished = [&]() -> std::unique_ptr<const RvcIndex> {
        if (index->size() == 0 || ! std::all_of (index->vectors.begin(), index->vectors.end(), [] (float v) { return std::isfinite (v); }))
            return wrong();
        const auto& k = voice::kernels();
        const auto lengths = [&k, wanted] (const std::vector<float>& rows, std::vector<float>& to) {
            for (std::size_t i = 0; i < rows.size(); i += (std::size_t) wanted)
                to.push_back (k.dot (rows.data() + i, rows.data() + i, wanted));
        };
        lengths (index->vectors, index->squares);
        lengths (index->centres, index->middles);
        return std::move (index);
    };
    std::uint32_t what = 0;
    std::int64_t all = 0, coarse = 0;
    std::uint64_t lists = 0, probes = 0, numbers = 0;
    if (! get (what))
        return wrong();
    if (what == word ("IxF2")) // a small voice: no lists
    {
        if (! header (all) || ! get (numbers) || numbers != (std::uint64_t) all * wide || ! floats (index->vectors, numbers))
            return wrong();
        index->centres.assign (index->width, 0.0f);
        index->first = { 0, (std::size_t) all };
        return finished();
    }
    if (what != word ("IwFl") || ! header (all) || ! get (lists) || ! get (probes) || lists < 1 || lists > (1u << 20) || probes < 1)
        return wrong();
    if (! get (what) || what != word ("IxF2") || ! header (coarse) || ! get (numbers) || (std::uint64_t) coarse != lists || numbers != lists * wide || ! floats (index->centres, numbers))
        return wrong();
    std::uint8_t map = 0;
    std::uint64_t mapped = 0;
    if (! get (map) || ! get (mapped) || map > 1 || mapped > left / 8) // a table that says where a vector went: nobody asks
        return wrong();
    in.seekg ((std::streamoff) (mapped * 8), std::ios::cur);
    left -= mapped * 8;
    std::uint64_t again = 0, bytes = 0, count = 0;
    std::uint32_t form = 0;
    if (! get (what) || what != word ("ilar") || ! get (again) || ! get (bytes) || again != lists || bytes != wide * 4 || ! get (form) || ! get (count) || count > 2 * lists || count * 8 > left)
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
        if (n > left / (bytes + 8) || ! floats (index->vectors, n * wide))
            return wrong();
        in.seekg ((std::streamoff) (n * 8), std::ios::cur); // their numbers in the training
        left -= n * 8;
        index->first.push_back (index->size());
    }
    if (index->size() != (std::size_t) all)
        return wrong();
    return finished();
}

void RvcIndex::move (float* x, float share, const std::vector<Near>& near) const
{
    double sum = 0.0;
    std::array<double, 8> weight {};
    const auto count = std::min<std::size_t> (8, near.size());
    for (std::size_t k = 0; k < count; ++k)
        sum += weight[k] = 1.0 / std::pow (std::max ((double) near[k].far, 1.0e-6), 2.0);
    std::array<float, 768> mean {};
    for (std::size_t k = 0; k < count; ++k)
    {
        const float* y = vectors.data() + near[k].which * width;
        const auto w = (float) (weight[k] / sum);
        for (std::size_t c = 0; c < width; ++c)
            mean[c] += w * y[c];
    }
    for (std::size_t c = 0; c < width; ++c)
        x[c] += share * (mean[c] - x[c]);
}

void RvcIndex::lean (float* x, float share) const
{
    if (share <= 0.0f)
        return;
    // The lists whose middles are nearest, and in them the nearest sounds. Distances from products: |x|^2 + |y|^2 - 2 x y.
    const auto& k = voice::kernels();
    const float own = k.dot (x, x, (int) width);
    std::vector<float> products;
    const auto among = [&] (const std::vector<float>& rows, const std::vector<float>& lengths, std::size_t from, std::size_t to, std::vector<Near>& found) {
        products.resize (to - from);
        k.multiply (rows.data() + from * width, (int) (to - from), (int) width, (int) width, x, products.data());
        for (std::size_t i = from; i < to; ++i)
            found.push_back ({ std::max (0.0f, own + lengths[i] - 2.0f * products[i - from]), i });
    };
    std::vector<Near> lists, best;
    among (centres, middles, 0, first.size() - 1, lists);
    std::partial_sort (lists.begin(), lists.begin() + (std::ptrdiff_t) probes, lists.end());
    for (std::size_t p = 0; p < probes; ++p)
        if (const auto l = lists[p].which; first[l + 1] > first[l])
            among (vectors, squares, first[l], first[l + 1], best);
    if (best.empty())
        return;
    const auto count = std::min<std::size_t> (8, best.size());
    std::partial_sort (best.begin(), best.begin() + (std::ptrdiff_t) count, best.end());
    best.resize (count);
    move (x, share, best);
}

void RvcIndex::leanAll (float* x, int count, float share, bool whole) const
{
    if (share <= 0.0f || count <= 0)
        return;
    // Distances from products: |x|^2 + |y|^2 - 2 x y. A hundred kilobytes of vectors at a time stay in the fast memory while all rows ask for them.
    const auto& k = voice::kernels();
    const auto block = std::max<std::size_t> (1, (std::size_t) (96 * 1024) / (4 * width));
    std::vector<float> products (block);
    std::vector<std::vector<Near>> best ((std::size_t) count);
    std::vector<float> own ((std::size_t) count);
    for (int r = 0; r < count; ++r)
        own[(std::size_t) r] = k.dot (x + (std::size_t) r * width, x + (std::size_t) r * width, (int) width);
    // Of a large index only the lists that lie near to one of the rows: a tenth of all for each, where a neighbour of this row practically always is. The rows are moments of the same sound and want the same lists.
    const std::size_t lists = first.size() - 1, some = std::max<std::size_t> (16, lists / 10);
    std::vector<char> wanted (lists, whole || lists <= 2 * some || size() < 3000 ? 1 : 0);
    if (std::find (wanted.begin(), wanted.end(), 0) != wanted.end())
    {
        std::vector<float> near (lists);
        std::vector<Near> order (lists);
        for (std::size_t r = 0; r < (std::size_t) count; ++r)
        {
            k.multiply (centres.data(), (int) lists, (int) width, (int) width, x + r * width, near.data());
            for (std::size_t i = 0; i < lists; ++i)
                order[i] = { middles[i] - 2.0f * near[i], i };
            std::nth_element (order.begin(), order.begin() + (std::ptrdiff_t) some, order.end());
            for (std::size_t i = 0; i < some; ++i)
                wanted[order[i].which] = 1;
        }
    }
    std::vector<std::pair<std::size_t, std::size_t>> parts;
    for (std::size_t l = 0; l < lists; ++l)
        if (wanted[l] != 0)
            for (std::size_t from = first[l]; from < first[l + 1]; from += block)
            {
                if (! parts.empty() && parts.back().first + parts.back().second == from && parts.back().second + first[l + 1] - from <= block)
                    parts.back().second += first[l + 1] - from;
                else
                    parts.emplace_back (from, std::min (block, first[l + 1] - from));
            }
    for (const auto& [from, n] : parts)
    {
        for (std::size_t r = 0; r < (std::size_t) count; ++r)
        {
            k.multiply (vectors.data() + from * width, (int) n, (int) width, (int) width, x + r * width, products.data());
            auto& b = best[r];
            for (std::size_t i = 0; i < n; ++i)
            {
                const float far = std::max (1.0e-8f, own[r] + squares[from + i] - 2.0f * products[i]);
                if (b.size() == 8 && far >= b.back().far)
                    continue;
                const Near next { far, from + i };
                b.insert (std::upper_bound (b.begin(), b.end(), next), next);
                if (b.size() > 8)
                    b.pop_back();
            }
        }
    }
    for (std::size_t r = 0; r < (std::size_t) count; ++r)
        move (x + r * width, share, best[r]);
}
} // namespace zygote::large
