// The natural engine a moment at a time (Large/NaturalLive.h) with stand-ins for its networks: whatever is worked out about a moment has to land at this moment.
#include "Large/NaturalLive.h"
#include "Large/Scribe.h"
#include "Support/Echo.h"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <numbers>

using namespace zygote::large;
using namespace zygote::test;
using Catch::Approx;

namespace
{
constexpr double kRate = 44100.0;

struct Folder
{
    std::filesystem::path path = std::filesystem::temp_directory_path() / ("zygote voice live test " + std::to_string (std::random_device {}()));
    explicit Folder (bool quick = true) { installEcho (path, quick); }
    ~Folder()
    {
        std::error_code ec;
        std::filesystem::remove_all (path, ec);
    }
    [[nodiscard]] LargeNets::Setup setup() const { return { ZYGOTE_ORT_LIBRARY, path, -1, 2 }; }
};

NaturalVoice voiceOf (const Folder& f, bool bright, bool mends = false)
{
    LargeNets nets (f.setup());
    NaturalVoice v;
    std::string error;
    INFO (error);
    REQUIRE (NaturalVoice::make (nets, bursts (kRate, 12.0, bright, 7), v, nullptr, error, mends));
    return v;
}

/** A whole performance, as LiveStream would send it. */
std::vector<float> all (NaturalMoments& m, std::vector<float> x)
{
    const auto length = x.size(), step = (std::size_t) m.step();
    x.resize ((length + step - 1) / step * step + step + (std::size_t) m.reach(), 0.0f);
    std::vector<float> y (x.size());
    std::string error;
    for (std::size_t at = 0; at < length; at += step)
        REQUIRE (m.next (x.data() + at, y.data() + at, error));
    y.resize (length);
    return y;
}
} // namespace

TEST_CASE ("Live, everything lands where it belongs", "[live][natural]")
{
    const bool quick = GENERATE (true, false);
    const Folder folder (quick);
    const bool mends = GENERATE (false, true);
    const auto size = NaturalMoments::kSizes[(std::size_t) GENERATE (0, 1)];
    const auto voice = voiceOf (folder, true, mends);
    auto talk = std::make_shared<NaturalMoments::Talk>();
    talk->expression = 0.0f; // his loudness would hide it if the networks were late
    std::string error;
    const auto m = NaturalMoments::open (folder.setup(), voice, size, mends, mends, talk, nullptr, error);
    INFO (error << ", " << size.chunk << " rows, mends " << mends << ", quick " << quick);
    REQUIRE (m != nullptr);
    CHECK (m->step() == size.chunk * 512);
    CHECK (m->reach() == size.ahead * 512);
    const auto x = bursts (kRate, 14.0, false);
    const auto y = all (*m, x);
    CHECK (laterBy (x, y, kRate, 1.0) == Approx (0.0).margin (0.0101)); // a row has 11.6 ms, a value of the ear 20
    CHECK (std::all_of (y.begin(), y.end(), [] (float v) { return std::isfinite (v) && std::abs (v) < 2.0f; }));
    // An octave lies between the two; who keeps his voice keeps his key too.
    CHECK (talk->moved.load() == Approx (mends ? 0.0 : 12.0).margin (0.3));
    // Eight seconds of voice are not in this yet, or just.
    m->reset();
    const auto again = all (*m, x);
    CHECK (again == y);
}

TEST_CASE ("Live, the performer is known after eight seconds of voice and stays who he is", "[live][natural]")
{
    const Folder folder;
    const auto voice = voiceOf (folder, true);
    auto talk = std::make_shared<NaturalMoments::Talk>();
    std::string error;
    const auto m = NaturalMoments::open (folder.setup(), voice, NaturalMoments::kSizes[1], false, false, talk, nullptr, error);
    INFO (error);
    REQUIRE (m != nullptr);
    (void) all (*m, bursts (kRate, 9.0, false));
    CHECK (talk->his[0].load() == 0.0f);
    (void) all (*m, bursts (kRate, 12.0, false));
    REQUIRE (talk->his[0].load() > 0.0f);
    CHECK (talk->his[10].load() == Approx (179.3).margin (1.0));
    // Another session begins with this and does not have to learn it.
    m->reset();
    (void) all (*m, bursts (kRate, 1.0, false));
    CHECK (talk->moved.load() == Approx (12.0).margin (0.3));
    // As performed; and then two semitones more.
    talk->key = NaturalMoments::Key::Kept;
    talk->semitones = 2.0f;
    (void) all (*m, bursts (kRate, 1.0, false));
    CHECK (talk->moved.load() == Approx (2.0));
    // Somebody else: learnt anew.
    talk->his[0] = 0.0f;
    (void) all (*m, bursts (kRate, 1.0, true));
    CHECK (talk->his[0].load() == 0.0f);
}

TEST_CASE ("Live, the key is chosen with the first sound and then changes only where nothing sounds", "[live][natural]")
{
    const Folder folder;
    const auto voice = voiceOf (folder, true); // an octave above what the stand-in hears in a dark sound
    auto talk = std::make_shared<NaturalMoments::Talk>();
    talk->key = NaturalMoments::Key::Song;
    std::string error;
    const auto m = NaturalMoments::open (folder.setup(), voice, NaturalMoments::kSizes[0], false, false, talk, nullptr, error);
    INFO (error);
    REQUIRE (m != nullptr);
    std::mt19937 dice (3);
    std::normal_distribution<float> normal;
    std::vector<float> x;
    double before = 0.0, soft = 0.0;
    enum { Nothing, Dark, Bright };
    const auto sound = [&] (double seconds, int kind) {
        for (int i = 0; i < (int) (seconds * kRate); ++i)
        {
            const double v = normal (dice);
            soft += 0.095 * (v - soft);
            x.push_back ((float) (kind == Nothing ? 0.0 : kind == Bright ? 0.15 * (v - before) : 0.8 * soft));
            before = v;
        }
        return (double) x.size() / kRate;
    };
    const double begins = sound (0.4, Nothing);
    (void) sound (1.0, Dark);
    const double pauses = sound (3.0, Bright), goesOn = pauses + 0.2;
    (void) sound (0.2, Nothing);
    (void) sound (1.0, Bright);
    const auto step = (std::size_t) m->step();
    x.resize (x.size() / step * step + step + (std::size_t) m->reach(), 0.0f);
    std::vector<float> y (step);
    int first = 0, held = 0, after = 0;
    for (std::size_t at = 0; at + step + (std::size_t) m->reach() <= x.size(); at += step)
    {
        REQUIRE (m->next (x.data() + at, y.data(), error));
        const double from = (double) at / kRate, to = from + (double) step / kRate, heard = to + (double) m->reach() / kRate, moved = talk->moved.load();
        INFO (from << " s to " << to << " s: " << moved);
        if (heard < begins)
            CHECK (moved == 0.0); // nobody has made a sound
        else if (heard > begins + 0.08 && to < pauses)
        {
            CHECK (moved == Approx (12.0)); // from the first sound on, and as long as it goes on, whatever he does
            ++(from < begins + 1.0 ? first : held);
        }
        else if (from > goesOn + 0.1)
        {
            CHECK (moved == 0.0); // most of what he does is high enough for the voice: the pause was the moment to go there
            ++after;
        }
    }
    CHECK ((first > 4 && held > 15 && after > 4));
}

TEST_CASE ("Live, what is missing is said and nothing is loud in silence", "[live][natural]")
{
    const Folder folder;
    const auto voice = voiceOf (folder, false);
    auto talk = std::make_shared<NaturalMoments::Talk>();
    std::string error;
    {
        const auto m = NaturalMoments::open (folder.setup(), voice, NaturalMoments::kSizes[1], false, false, talk, nullptr, error);
        REQUIRE (m != nullptr);
        const auto y = all (*m, std::vector<float> ((std::size_t) (4.0 * kRate), 0.0f));
        CHECK (std::all_of (y.begin(), y.end(), [] (float v) { return std::abs (v) < 1.0e-3f; }));
    }
    int asked = 0;
    CHECK (NaturalMoments::open (folder.setup(), voice, NaturalMoments::kSizes[1], false, false, talk, [&asked] (double) { return ++asked < 3; }, error) == nullptr);
    CHECK (error == "Stopped.");
    std::filesystem::remove (folder.path / "live.24.12.onnx");
    CHECK (NaturalMoments::open (folder.setup(), voice, NaturalMoments::kSizes[1], false, false, talk, nullptr, error) == nullptr);
    CHECK (! error.empty());
}

TEST_CASE ("Live, the voice gets its own colour back", "[live][natural]")
{
    // A copy of a voice that lacks 4 dB above 4 kHz.
    std::mt19937 dice (2);
    std::normal_distribution<float> normal;
    const auto& hz = middlesForSound();
    const auto rows = [&] (int n, double lack) {
        std::vector<float> x;
        for (int t = 0; t < n; ++t)
            for (std::size_t b = 0; b < LiveTone::kBands; ++b)
                x.push_back ((float) (-1.0 - 0.00025 * hz[b] + 0.6 * normal (dice) + std::sin (t / 40.0) - (t % 160 > 120 ? 6.0 : 0.0) + (hz[b] > 4000.0 ? lack : 0.0) * std::numbers::ln10 / 20.0));
        return x;
    };
    LiveTone tone;
    tone.prepare (rows (775, 0.0), 0.8);
    const auto mean = [&] (const std::array<float, LiveTone::kBands>& g, double from, double to) {
        double s = 0.0, n = 0.0;
        for (std::size_t b = 0; b < g.size(); ++b)
            if (hz[b] > from && hz[b] < to)
            {
                s += g[b] * 20.0 / std::numbers::ln10;
                n += 1.0;
            }
        return s / n;
    };
    CHECK (mean (tone.gain (false), 0.0, 20000.0) == 0.0); // nothing has been heard yet
    for (int k = 0; k < 40; ++k)
        tone.hear (rows (24, -4.0).data(), 24);
    const auto g = tone.gain (false), sung = tone.gain (true);
    CHECK (std::abs (mean (g, 300.0, 3000.0)) < 0.4);
    CHECK (mean (g, 5000.0, 14000.0) == Approx (2.9).margin (0.4)); // eight tenths of the way, and a little doubt
    CHECK (std::abs (mean (sung, 0.0, 700.0)) < 0.05);
    CHECK (std::all_of (g.begin(), g.end(), [] (float v) { return std::abs (v) * 20.0 / std::numbers::ln10 <= 6.001; }));
    tone.prepare (rows (775, 0.0), 0.0);
    tone.hear (rows (240, -4.0).data(), 240);
    CHECK (mean (tone.gain (false), 0.0, 20000.0) == 0.0);
}

TEST_CASE ("Without a text the restoration hears exactly what it has always heard", "[natural][scribe]")
{
    const Folder folder;
    LargeNets nets (folder.setup());
    const auto x = bursts (16000.0, 5.0, false);
    std::string error;
    std::vector<float> plain, empty, told, voice;
    REQUIRE (nets.words (x, plain, nullptr, error, true));
    const Script nothing;
    REQUIRE (nets.words (x, empty, nullptr, error, true, &nothing));
    CHECK (plain == empty);
    Script script;
    script.words.push_back ({ "ciao", 1.0, 1.5, 0.9f });
    REQUIRE (nets.words (x, told, nullptr, error, true, &script));
    CHECK (told.size() == plain.size());
    CHECK (std::all_of (told.begin(), told.end(), [] (float v) { return v == Approx (0.05f); })); // four letters and a gap: the ear that reads has been asked
    // A voice that is copied is never heard by it.
    REQUIRE (nets.words (x, voice, nullptr, error, false, &script));
    CHECK (voice == plain); // the stand-ins of the two ears say the same
}
