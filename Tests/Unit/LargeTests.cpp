#include "Large/LargeEngine.h"
#include "Large/Recipe.h"
#include "Large/Rvc/RvcVoice.h"
#include "Large/Sha256.h"
#include "Large/Surface.h"
#include "Support/Networks.h"
#include "Support/TinyWeights.h"

#include <catch2/generators/catch_generators.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <fstream>
#include <limits>
#include <string>

using namespace zygote::large;
namespace tiny = zygote::test::tiny;

namespace
{
struct Folder
{
    std::filesystem::path path = std::filesystem::temp_directory_path() / ("zygote_large_" + std::to_string (std::hash<std::string> {} (__TIME__) % 100000) + "_" + std::to_string (count++));
    Folder() { std::filesystem::create_directories (path); }
    ~Folder()
    {
        std::error_code ec;
        std::filesystem::remove_all (path, ec);
    }
    static inline int count = 0;
};

std::string hashOf (std::string_view s)
{
    Sha256 h;
    h.add (s.data(), s.size());
    return h.finish();
}

void write (const std::filesystem::path& p, const std::vector<std::uint8_t>& b)
{
    std::ofstream (p, std::ios::binary).write (reinterpret_cast<const char*> (b.data()), (std::streamsize) b.size());
}

std::vector<float> floatsOf (const std::filesystem::path& p)
{
    std::vector<float> v (std::filesystem::file_size (p) / 4);
    std::ifstream (p, std::ios::binary).read (reinterpret_cast<char*> (v.data()), (std::streamsize) (v.size() * 4));
    return v;
}

/** The table of the small safetensors file: x.weight normalised by rows with the lengths y, and z, a single number. */
std::string table (std::string_view hash, std::string_view more = {})
{
    return "zygote weights 1\nfile\tsafe.bin\nurl\thttps://example.org/safe.bin\nbytes\t" + std::to_string (tiny::safe.size()) + "\nsha256\t" + std::string (hash)
           + "\nlicence\tMIT\nsize\t128\ninput\tx\t3 2\noutput\ty\t2 2\nnorm\t0\t6\t0\tx.weight\ty\ncopy\t64\t1\tz\n" + std::string (more);
}
} // namespace

TEST_CASE ("Fingerprints are those of the standard", "[large]")
{
    CHECK (hashOf ("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK (hashOf ("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK (hashOf ("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") == "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
    // In pieces of every size the answer stays the same.
    const std::string a (1000, 'a');
    Sha256 h;
    for (std::size_t i = 0, n = 1; i < a.size(); i += n, n = n % 97 + 1)
        h.add (a.data() + i, std::min (n, a.size() - i));
    CHECK (h.finish() == hashOf (a));
}

TEST_CASE ("The table of a network is read strictly", "[large]")
{
    const std::string hash (64, 'a');
    const auto r = Recipe::read ("tiny", table (hash));
    REQUIRE (r);
    CHECK ((r->pieces.size() == 2 && r->pieces[0].axis == 0 && r->pieces[0].length == "y" && r->pieces[1].axis == -1 && r->pieces[1].at == 64));
    CHECK ((r->inputs == std::vector<std::vector<std::int64_t>> { { 3, 2 } } && r->licence == "MIT"));
    CHECK_FALSE (Recipe::read ("tiny", ""));
    CHECK_FALSE (Recipe::read ("tiny", "something else"));
    CHECK_FALSE (Recipe::read ("tiny", table (hash, "copy\t124\t2\tz\n"))); // beyond the end
    CHECK_FALSE (Recipe::read ("tiny", table (hash, "copy\t3\t1\tz\n")));   // between two numbers
    CHECK_FALSE (Recipe::read ("tiny", table (hash, "copy\t-4\t1\tz\n")));
    CHECK_FALSE (Recipe::read ("tiny", table (hash, "copy\t0\t99999999999999999999\tz\n")));
    CHECK_FALSE (Recipe::read ("tiny", table (hash, "run\tcalc.exe\n")));
}

TEST_CASE ("Official weights are laid down for the graph, and only the official ones", "[large]")
{
    Folder f;
    const auto official = f.path / "safe.bin", weights = f.path / "tiny.weights";
    write (official, tiny::safe);
    const std::string hash = hashOf ({ reinterpret_cast<const char*> (tiny::safe.data()), tiny::safe.size() });
    std::string error;
    SECTION ("the right file")
    {
        double last = 0.0;
        const auto r = Recipe::read ("tiny", table (hash));
        REQUIRE (install (*r, official, weights, [&] (double x) { CHECK (x >= last); last = x; return true; }, error));
        CHECK (last > 0.5);
        const auto v = floatsOf (weights);
        REQUIRE (v.size() == 32);
        const float a = 3.0f / std::sqrt (0.3125f), b = -7.0f / std::sqrt (3.125f);
        const float want[] { 0.0f, 0.25f * a, 0.5f * a, 0.75f * b, b, 1.25f * b };
        for (std::size_t i = 0; i < 6; ++i)
            CHECK (std::abs (v[i] - want[i]) < 1.0e-6f);
        CHECK ((v[16] == 1.5f && v[17] == 0.0f && v[31] == 0.0f));
        CHECK_FALSE (std::filesystem::exists (f.path / "tiny.weights.part"));

        // The graph finds its weights beside it and gives the answers of the laboratory.
        write (f.path / "tiny.onnx", tiny::graph);
        if (! std::filesystem::exists (ZYGOTE_ORT_LIBRARY))
            SKIP ("ONNX Runtime is not here");
        const auto runtime = Runtime::open (ZYGOTE_ORT_LIBRARY, error);
        INFO (error);
        REQUIRE (runtime != nullptr);
        Runtime::Options o;
        o.threads = 1;
        auto net = runtime->network (f.path / "tiny.onnx", o, error);
        REQUIRE (net != nullptr);
        std::vector<float> numbers { 1, 2, 3, 4, 5, 6 }; // x (3, 2), then y (2, 2)
        for (int row = 0; row < 2; ++row)
            for (int c = 0; c < 2; ++c)
            {
                float s = 0.0f;
                for (int k = 0; k < 3; ++k)
                    s += want[3 * row + k] * (numbers[(std::size_t) (2 * k + c)] + 1.5f);
                numbers.push_back (s);
            }
        Distance far;
        REQUIRE (check (*net, *r, numbers, far, error));
        CHECK ((far.worst < 1.0e-4 && far.loudest > 1.0 && far.share < 1.0e-4 && far.same() && far.close()));
        numbers.back() += 1.0f;
        REQUIRE (check (*net, *r, numbers, far, error));
        CHECK ((far.worst > 0.9 && ! far.same()));
        std::vector<Array> y;
        CHECK_FALSE (net->run ({ Array { { 4, 1 }, { 1, 2, 3, 4 } } }, y, error)); // another shape: a message, no crash
        CHECK_FALSE (error.empty());
        CHECK (runtime->network (f.path / "missing.onnx", o, error) == nullptr);
    }
    SECTION ("another file of the same size")
    {
        auto other = tiny::safe;
        other.back() ^= 1;
        write (official, other);
        CHECK_FALSE (install (*Recipe::read ("tiny", table (hash)), official, weights, nullptr, error));
        CHECK (error.find ("fingerprint") != std::string::npos);
        CHECK_FALSE (std::filesystem::exists (weights));
    }
    SECTION ("a tensor that is not there, or of another size")
    {
        CHECK_FALSE (install (*Recipe::read ("tiny", table (hash, "copy\t96\t1\tnobody\n")), official, weights, nullptr, error));
        CHECK_FALSE (install (*Recipe::read ("tiny", table (hash, "copy\t96\t3\tz\n")), official, weights, nullptr, error));
        CHECK_FALSE (std::filesystem::exists (weights));
        CHECK_FALSE (std::filesystem::exists (f.path / "tiny.weights.part"));
    }
    SECTION ("stopped on the way")
    {
        CHECK_FALSE (install (*Recipe::read ("tiny", table (hash)), official, weights, [] (double x) { return x < 0.5; }, error));
        CHECK_FALSE (std::filesystem::exists (weights));
    }
}

TEST_CASE ("Numbers of 16 bits are the nearest ones", "[large]")
{
    CHECK (halfOf (0.0f) == 0x0000);
    CHECK (halfOf (-0.0f) == 0x8000);
    CHECK (halfOf (1.0f) == 0x3c00);
    CHECK (halfOf (-1.5f) == 0xbe00);
    CHECK (halfOf (1.0f / 3.0f) == 0x3555);
    CHECK (halfOf (1.00048828125f) == 0x3c00);  // half way: to even
    CHECK (halfOf (1.00146484375f) == 0x3c02);
    CHECK (halfOf (65504.0f) == 0x7bff);
    CHECK (halfOf (65519.0f) == 0x7bff);
    CHECK (halfOf (65520.0f) == 0x7c00);
    CHECK (halfOf (6.103515625e-5f) == 0x0400);
    CHECK (halfOf (6.0975552e-5f) == 0x03ff);
    CHECK (halfOf (5.9604645e-8f) == 0x0001);
    CHECK (halfOf (2.9802322e-8f) == 0x0000);
    CHECK (halfOf (8.9406967e-8f) == 0x0002);
    CHECK (halfOf (std::numeric_limits<float>::infinity()) == 0x7c00);
    CHECK ((halfOf (std::numeric_limits<float>::quiet_NaN()) & 0x7fff) > 0x7c00);

    Folder f;
    const auto official = f.path / "safe.bin", weights = f.path / "tiny.weights";
    write (official, tiny::safe);
    const std::string hash = hashOf ({ reinterpret_cast<const char*> (tiny::safe.data()), tiny::safe.size() });
    std::string error;
    const auto r = Recipe::read ("tiny", table (hash, "half\t96\t1\tz\n"));
    REQUIRE (r);
    REQUIRE (install (*r, official, weights, nullptr, error));
    std::uint16_t z = 0;
    std::ifstream in (weights, std::ios::binary);
    in.seekg (96);
    in.read (reinterpret_cast<char*> (&z), 2);
    CHECK (z == halfOf (1.5f));
    CHECK (std::filesystem::file_size (weights) == 128);
}

TEST_CASE ("A graph that reckons with 16 bits is no broken graph", "[large]")
{
    // A network that says what it is told to say, whatever it is given.
    struct Says : Network
    {
        std::vector<float> answer;
        bool run (const std::vector<Array>&, std::vector<Array>& answers, std::string&) override { answers = { { { 1, (std::int64_t) answer.size() }, answer } }; return true; }
        bool run (const std::vector<Array>&, const Recall&, Memory&, std::vector<Array>&, std::string&) override { return false; }
        std::shared_ptr<const Kept> blank (std::size_t, std::string&) override { return nullptr; }
        std::int64_t width (const std::string&) const override { return 0; }
    } net;
    Recipe r;
    r.name = "says";
    r.inputs = { { 1, 2 } };
    r.output = { 1, 1000 };
    std::vector<float> numbers { 0.5f, -0.5f };
    for (int i = 0; i < 1000; ++i)
        numbers.push_back (i == 7 ? 20.0f : std::sin (0.7f * (float) i)); // most answers are small, one is large, as in the ear
    const std::vector<float> wanted (numbers.begin() + 2, numbers.end());
    Distance far;
    std::string error;
    const auto judge = [&] (auto&& change) {
        net.answer = wanted;
        for (std::size_t i = 0; i < net.answer.size(); ++i)
            change (i, net.answer[i]);
        REQUIRE (check (net, r, numbers, far, error));
    };
    judge ([] (std::size_t, float&) {});
    CHECK ((far.same() && far.close() && far.share == 0.0 && far.loudest == 20.0));
    judge ([] (std::size_t i, float& v) { v += i == 7 ? 2.0f : 0.02f * std::cos (3.0f * (float) i); }); // one number is off by a tenth of the loudest: fine for a card, not for the processor
    CHECK ((far.worst > 1.9 && ! far.same() && far.close()));
    judge ([] (std::size_t, float& v) { v = 0.0f; });
    CHECK ((! far.same() && ! far.close()));
    judge ([] (std::size_t i, float& v) { v = (i % 2 == 0 ? 1.0f : -1.0f) * (float) (i % 5); });
    CHECK_FALSE (far.close());
    judge ([] (std::size_t i, float& v) { v = i == 500 ? std::numeric_limits<float>::quiet_NaN() : v; });
    CHECK ((! far.same() && ! far.close()));
}

TEST_CASE ("What is no runtime is refused", "[large]")
{
    std::string error;
    CHECK (Runtime::open ("onnxruntime.dll", error) == nullptr); // never by its name alone: Windows has another one
    CHECK_FALSE (error.empty());
    CHECK (Runtime::open (std::filesystem::temp_directory_path() / "nothing_here.dll", error) == nullptr);
    CHECK (Runtime::open ("C:/Windows/System32/kernel32.dll", error) == nullptr);
}

TEST_CASE ("A sound that is nothing but its envelopes has no surface, and rates do not matter", "[large][surface]")
{
    using namespace zygote;
    std::vector<voice::TargetFrame> targets (172);
    for (std::size_t t = 0; t < targets.size(); ++t)
    {
        targets[t].f0 = 160.0;
        targets[t].envelope.clear();
        for (std::size_t b = 0; b < (std::size_t) voice::kBands; ++b)
        {
            const double hz = voice::bandAxis().centre[b];
            targets[t].envelope.harmonic[b] = (float) (-20.0 - 9.0 * std::log2 (1.0 + hz / 500.0));
            targets[t].envelope.noise[b] = -75.0f;
        }
    }
    const auto x = soundFrom (targets);
    const auto far = [&] (double rate) {
        const auto y = resample (x, 44100.0, rate);
        voice::Track track;
        voice::analyseRecording (y.data(), (int) y.size(), rate, {}, track);
        const auto s = surfaceOf (y, rate, track);
        REQUIRE (s.size() == (std::size_t) track.frames() * (std::size_t) voice::kSurface);
        double sum = 0.0;
        int n = 0;
        for (int t = 20; t < track.frames() - 20; ++t)
            for (int c = 4; c < 90; ++c, ++n) // up to 9 kHz
                sum += std::pow (s[(std::size_t) (t * voice::kSurface + c)], 2.0);
        return 8.686 * std::sqrt (sum / n);
    };
    CHECK (far (44100.0) < 2.0); // real voices: 4.4 dB
    CHECK (far (48000.0) < 2.0);
}

TEST_CASE ("What a voice shows beyond its envelopes is learnt from the reference", "[large][surface]")
{
    using namespace zygote;
    std::string error;
    test::TestFinish finish { 1.0f, { 1.0f }, 0, 9000, true };
    const auto bytes = test::coreFile (48, 24, { 1, 0 }, 1, false, finish);
    const auto core = voice::CoreNet::read (bytes.data(), bytes.size(), error);
    INFO (error);
    REQUIRE (core != nullptr);
    REQUIRE (core->finish.surface.size() == 25u * 128u);
    const auto x = test::singer (44100.0, 6.0, 170.0);
    std::vector<voice::ReferenceTake> takes (1);
    voice::analyseRecording (x.data(), (int) x.size(), 44100.0, {}, takes[0].track);
    voice::VoiceNormal normal;
    REQUIRE (voice::normalOf ({ &takes[0].track }, normal));
    takes[0].content = voice::listen (test::randomListener(), takes[0].track, normal.top);
    const auto without = voice::buildVoice (core, takes, 1.0, error);
    REQUIRE (without != nullptr);
    CHECK (without->surface.empty()); // nobody has measured it
    const auto shape = [] (int c) { return (float) (0.6 * std::sin (0.1 * c)); };
    for (int t = 0; t < takes[0].track.frames(); ++t)
        for (int c = 0; c < voice::kSurface; ++c)
            takes[0].surface.push_back (shape (c));
    const auto v = voice::buildVoice (core, takes, 1.0, error);
    REQUIRE (v != nullptr);
    REQUIRE (v->surface.size() == 25u * 128u);
    auto all = std::make_shared<voice::VoiceModel> (*v); // the common part alone
    for (std::size_t r = 0; r < 25; ++r)
        for (std::size_t c = 0; c < 128; ++c)
            all->surface[c * 25 + r] = core->finish.surface[r * 128 + c];
    voice::CoreStream s;
    s.prepare (core);
    std::vector<float> phi (24);
    double own = 0.0, common = 0.0;
    std::array<float, 128> y {};
    for (int t = 0; t < 200; ++t)
    {
        voice::CoreInput in;
        in.content = takes[0].content[(std::size_t) t];
        in.performance[0] = 1.0f;
        if (s.push (&in, v->steering, phi.data()) < 0)
            continue;
        v->show (phi.data(), y);
        for (int c = 0; c < 128; ++c)
            own += std::pow (y[(std::size_t) c] - shape (c), 2.0);
        all->show (phi.data(), y);
        for (int c = 0; c < 128; ++c)
            common += std::pow (y[(std::size_t) c] - shape (c), 2.0);
    }
    CHECK (own < 0.1 * common);
}

TEST_CASE ("The index of an RVC voice is read as faiss writes it, and gives the neighbours that faiss gives", "[large][rvc]")
{
    const std::size_t D = GENERATE (768u, 256u); // version 2 and version 1
    const int width = (int) D;
    std::vector<std::uint8_t> b;
    const auto put = [&b] (const auto& v) { const auto* p = reinterpret_cast<const std::uint8_t*> (&v); b.insert (b.end(), p, p + sizeof (v)); };
    const auto word = [&b] (const char* s) { b.insert (b.end(), s, s + 4); };
    const auto header = [&] (std::int64_t n) { put ((std::int32_t) D); put (n); put ((std::int64_t) 1 << 20); put ((std::int64_t) 1 << 20); put ((std::uint8_t) 1); put ((std::int32_t) 1); };
    // Every vector is the same number in all places, so distances are easy: 768 times the square of the difference.
    const std::vector<float> list[2] { { 0.0f, 0.1f, 0.2f }, { 5.0f, 5.1f } };
    const auto row = [&put, D] (float v) { for (std::size_t c = 0; c < D; ++c) put (v); };
    const auto build = [&] (bool sparse) {
        b.clear();
        word ("IwFl"); header (5); put ((std::uint64_t) 2); put ((std::uint64_t) 1);
        word ("IxF2"); header (2); put ((std::uint64_t) (2 * D)); row (0.1f); row (5.0f);
        put ((std::uint8_t) 0); put ((std::uint64_t) 0);
        word ("ilar"); put ((std::uint64_t) 2); put ((std::uint64_t) (4 * D)); word (sparse ? "sprs" : "full");
        if (sparse) { put ((std::uint64_t) 4); for (const std::uint64_t v : { 0, 3, 1, 2 }) put (v); }
        else { put ((std::uint64_t) 2); for (const std::uint64_t v : { 3, 2 }) put (v); }
        for (const auto& l : list)
        {
            for (const float v : l) row (v);
            for (std::size_t i = 0; i < l.size(); ++i) put ((std::int64_t) i);
        }
    };
    Folder f;
    const auto file = f.path / "voice.index";
    std::string error;
    for (const bool sparse : { false, true })
    {
        build (sparse);
        write (file, b);
        const auto index = RvcIndex::read (file, width, error);
        INFO (error);
        REQUIRE (index != nullptr);
        CHECK (index->size() == 5);
        std::vector<float> x (D, 0.12f);
        index->lean (x.data(), 1.0f);
        double sum = 0.0, all = 0.0; // the list around 0.1 alone: one list is looked at
        for (const float v : list[0])
        {
            const double w = 1.0 / std::pow (D * std::pow (0.12 - v, 2.0), 2.0);
            sum += w * v;
            all += w;
        }
        CHECK (std::abs (x[17] - sum / all) < 1.0e-5);
        std::vector<float> half (D, 0.12f), none = half;
        index->lean (half.data(), 0.5f);
        CHECK (std::abs (half[3] - 0.5 * (0.12 + sum / all)) < 1.0e-5);
        index->lean (none.data(), 0.0f);
        CHECK (none[3] == 0.12f);
        // The live engine asks for the nearest of all: here the second list is so far away that it changes nothing.
        std::vector<float> two (2 * D, 0.12f);
        index->leanAll (two.data(), 2, 1.0f);
        CHECK (std::abs (two[5] - x[17]) < 1.0e-3);
        CHECK (two[5] == two[D + 5]);
        CHECK (RvcIndex::read (file, width == 768 ? 256 : 768, error) == nullptr); // of a voice of the other version
        CHECK (error.find ("version") != std::string::npos);
    }
    // A small voice has an index without lists.
    b.clear();
    word ("IxF2"); header (3); put ((std::uint64_t) (3 * D)); row (0.0f); row (0.1f); row (0.2f);
    write (file, b);
    {
        const auto index = RvcIndex::read (file, width, error);
        REQUIRE (index != nullptr);
        std::vector<float> x (D, 0.1f), all = x;
        index->lean (x.data(), 1.0f);
        index->leanAll (all.data(), 1, 1.0f);
        CHECK (std::abs (x[1] - 0.1f) < 1.0e-3f); // it lies on one of them
        CHECK (std::abs (all[1] - x[1]) < 1.0e-3f);
    }
    build (false);
    for (std::size_t at = 0; at < b.size(); at += at < 200 ? 7 : b.size() / 11)
    {
        write (file, { b.begin(), b.begin() + (std::ptrdiff_t) at });
        CHECK (RvcIndex::read (file, width, error) == nullptr);
    }
    for (const std::size_t at : { std::size_t { 0 }, std::size_t { 4 }, std::size_t { 33 }, std::size_t { 37 } }) // kind, width, distance, lists
    {
        auto bad = b;
        bad[at] ^= 0x55;
        bad[at + 1] ^= 0x7f;
        write (file, bad);
        CHECK (RvcIndex::read (file, width, error) == nullptr);
    }
    CHECK_FALSE (RvcKind::of (file, error)); // an index is no voice
    CHECK_FALSE (error.empty());
}
