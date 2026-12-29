// The scribe: Whisper large writes down what is said, and a corrected text finds its places in the sound. Without the weights: a hand that says a text by heart stands in for the network
// (ML/tools/make_tiny_weights.py, parrot); the rules around it are the real ones.
#include "Large/Scribe.h"
#include "Support/Parrot.h"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <filesystem>
#include <random>

using namespace zygote::large;
using Catch::Approx;

namespace
{
struct Parrot
{
    std::filesystem::path folder = std::filesystem::temp_directory_path() / ("zygote voice scribe test " + std::to_string (std::random_device {}()));
    Parrot() { zygote::test::installParrot (folder); }
    ~Parrot()
    {
        std::error_code ec;
        std::filesystem::remove_all (folder, ec);
    }
    [[nodiscard]] LargeNets nets() const { return LargeNets ({ ZYGOTE_ORT_LIBRARY, folder, -1, 2 }); }
};
} // namespace

TEST_CASE ("Text becomes the pieces that the network knows, and text again", "[large][scribe]")
{
    const auto s = Speller::read (zygote::test::parrotTable());
    REQUIRE (s != nullptr);
    CHECK (s->pieces (" ciao ciao") == std::vector<int> { 259, 259 });
    CHECK (s->pieces ("ciao") == std::vector<int> { 258 });
    CHECK (s->pieces (" ciao, no") == std::vector<int> { 259, ',', ' ', 'n', 'o' });
    CHECK (s->pieces ("a  ciao") == std::vector<int> { 'a', ' ', 259 }); // the last space goes with the word
    for (const std::string text : { "Perch\xc3\xa9 no? L'ombra \xe2\x80\x94 1984, it's  so.", "", " ", "\xe4\xbd\xa0\xe5\xa5\xbd", "broken \xc3" })
    {
        const auto p = s->pieces (text);
        CHECK (s->text (p) == text);
    }
    CHECK (s->language ("it") == 1);
    CHECK (s->language ("xx") == -1);
    CHECK (s->never (50300));
    CHECK_FALSE (s->never (scribe::kEnd));
    // Words begin with a space; a letter that is cut in two stays whole; a Chinese letter is a word by itself.
    const auto g = s->groups (s->pieces (" s\xc3\xac, ciao \xe4\xbd\xa0\xe5\xa5\xbd"));
    std::vector<std::string> words;
    for (const auto& w : g)
        words.push_back (s->text (w));
    CHECK (words == std::vector<std::string> { " s\xc3\xac,", " ciao", " \xe4\xbd\xa0", "\xe5\xa5\xbd" });

    auto damaged = zygote::test::parrotTable();
    CHECK (Speller::read (std::span<const char> (damaged).first (damaged.size() - 3)) == nullptr);
    CHECK (Speller::read (std::span<const char> (damaged).first (40)) == nullptr);
    damaged[0] = 'x';
    CHECK (Speller::read (damaged) == nullptr);
}

TEST_CASE ("The marks of time follow the rules that the network has learnt", "[large][scribe]")
{
    const auto s = Speller::read (zygote::test::parrotTable());
    REQUIRE (s != nullptr);
    const auto may = [&s] (std::vector<int> written, std::vector<std::pair<int, float>> likely = {}) {
        std::vector<float> next ((std::size_t) scribe::kPieces, 0.0f);
        for (const auto& [i, v] : likely)
            next[(std::size_t) i] = v;
        scribe::rules (next, written, *s);
        return [next] (int i) { return std::isfinite (next[(std::size_t) i]); };
    };
    const int zero = scribe::kMarks, ten = zero + 500;
    const auto first = may ({});
    CHECK ((first (zero) && first (zero + 50)));
    CHECK_FALSE ((first ('a') || first (scribe::kEnd) || first (zero + 51)));
    const auto begun = may ({ zero });
    CHECK (begun ('a'));
    CHECK_FALSE (begun (ten));
    // With as much for every piece the 1500 marks together are likelier than any single word ..
    const auto text = may ({ zero, 'a' });
    CHECK (text (ten));
    CHECK_FALSE ((text ('b') || text (zero)));
    // .. unless a word is likelier than all of them.
    const auto clear = may ({ zero, 'a' }, { { 'b', 20.0f } });
    CHECK ((clear ('b') && clear (ten)));
    const auto closed = may ({ zero, 'a', ten }, { { scribe::kEnd, 20.0f } });
    CHECK ((closed (scribe::kEnd) && closed (ten)));
    CHECK_FALSE ((closed ('b') || closed (ten - 1)));
    const auto again = may ({ zero, 'a', ten, ten });
    CHECK (again ('b'));
    CHECK_FALSE (again (ten + 5));
    CHECK_FALSE (again (50300)); // never
}

TEST_CASE ("The cheapest way through the looks never goes back and leaves nobody out", "[large][scribe]")
{
    std::mt19937 dice (5);
    std::uniform_real_distribution<float> one (-1.0f, 1.0f);
    for (int round = 0; round < 40; ++round)
    {
        const int n = 1 + round % 4, m = n + round % 5;
        std::vector<float> c ((std::size_t) (n * m));
        for (auto& v : c)
            v = one (dice);
        const auto got = scribe::cheapestWay (c, n, m);
        const auto priceOf = [&] (const std::vector<int>& first) {
            double sum = 0.0;
            for (int i = 0; i < n; ++i)
                for (int t = first[(std::size_t) i]; t < (i + 1 < n ? first[(std::size_t) i + 1] : m); ++t)
                    sum += c[(std::size_t) (i * m + t)];
            return sum;
        };
        REQUIRE (got[0] == 0);
        for (int i = 1; i < n; ++i)
            REQUIRE (got[(std::size_t) i] > got[(std::size_t) i - 1]);
        // All other ways cost as much or more.
        std::vector<int> way ((std::size_t) n, 0);
        const auto all = [&] (auto&& self, int i) -> void {
            if (i == n)
            {
                CHECK (priceOf (got) <= priceOf (way) + 1.0e-5);
                return;
            }
            for (int t = way[(std::size_t) i - 1] + 1; t <= m - n + i; ++t)
            {
                way[(std::size_t) i] = t;
                self (self, i + 1);
            }
        };
        all (all, 1);
    }
    CHECK (scribe::cheapestWay (std::vector<float> (6, 0.0f), 3, 2).size() == 3); // more words than moments: nothing breaks
}

TEST_CASE ("A scribe that has lost its way is noticed", "[large][scribe]")
{
    std::vector<int> round, fresh;
    for (int i = 0; i < 40; ++i)
    {
        round.push_back (i % 4);
        fresh.push_back (i);
    }
    CHECK (scribe::lost (round, -0.1));
    CHECK_FALSE (scribe::lost (fresh, -0.1));
    CHECK (scribe::lost (fresh, -1.2));
    CHECK_FALSE (scribe::lost (std::vector<int> { 1, 1, 1, 1 }, -0.1)); // too short to say
    CHECK (scribe::once (round) == 4);
    CHECK (scribe::once (fresh) == fresh.size());
    CHECK (scribe::once (std::vector<int> { 9, 8, 1, 2, 3, 4, 7, 1, 2, 3, 4 }) == 7);
}

TEST_CASE ("Languages without spaces keep their letters together", "[large][scribe]")
{
    const std::vector<SpokenWord> words { { "\xe4\xbd\xa0", 0.0, 0.5, 0.9f }, { "\xe5\xa5\xbd", 0.5, 1.0, 0.8f } };
    CHECK (Script { "zh", words }.text() == "\xe4\xbd\xa0\xe5\xa5\xbd");
    CHECK (Script { "it", { { "ciao", 0.0, 0.5, 0.9f }, { "no", 0.5, 1.0, 0.8f } } }.text() == "ciao no");
    const Parrot parrot;
    auto nets = parrot.nets();
    Script now;
    std::string error;
    REQUIRE (scribe::correct (nets, std::vector<float> (32000, 0.1f), { "zh", words }, "\xe4\xbd\xa0\xe5\xa5\xbd", true, now, nullptr, error)); // two words again, and nobody has to listen
    REQUIRE (now.words.size() == 2);
    CHECK (now.words[1].text == words[1].text);
    CHECK (now.words[1].sure == 1.0f);
}

TEST_CASE ("Words that were there before are found in a corrected text", "[large][scribe]")
{
    const std::vector<std::string> before { "Nel", "mezzo", "del", "cammino,", "di", "nostra", "vita" };
    CHECK (scribe::sameWords (before, { "nel", "mezzo", "del", "cammin", "di", "nostra", "vita." }) == std::vector<int> { 0, 1, 2, -1, 4, 5, 6 });
    CHECK (scribe::sameWords (before, { "Mezzo", "cammino", "della", "nostra" }) == std::vector<int> { 1, 3, -1, 5 });
    CHECK (scribe::sameWords (before, {}).empty());
    CHECK (scribe::sameWords ({}, { "a", "b" }) == std::vector<int> { -1, -1 });
}

TEST_CASE ("A long recording is written down window by window, with the time of every word", "[large][scribe]")
{
    const Parrot parrot;
    auto nets = parrot.nets();
    const auto x = zygote::test::parrotNoise (16000.0, 32.0, 25.0); // the second window is mostly empty: there the parrot says something else
    const auto cut = scribe::cuts (x);
    REQUIRE (cut.size() == 2);
    CHECK ((double) cut[0].second / 16000.0 == Approx (25.0).margin (0.12));
    CHECK (cut[1].second == x.size());
    Script s;
    std::string error;
    INFO (error);
    double last = 0.0;
    REQUIRE (scribe::write (nets, x, "", s, [&last] (double p) { return p >= last - 1.0e-9 && (last = p, true); }, error));
    CHECK (last == 1.0);
    CHECK (s.language == "it"); // both windows voted for it
    REQUIRE (s.text() == "ciao no s\xc3\xac");
    const double second = (double) cut[1].first / 16000.0;
    CHECK (s.words[0].start == 0.0);
    CHECK (s.words[0].end == Approx (2.0));
    CHECK (s.words[1].start == Approx (2.0));
    CHECK (s.words[1].end == Approx (4.0));
    CHECK (s.words[2].start == Approx (second));
    CHECK (s.words[2].end == Approx (second + 4.0));
    CHECK (s.words[0].sure == 0.999f); // only what a person has written is certain
    CHECK (scribe::write (nets, x, "en", s, nullptr, error));
    CHECK (s.language == "en"); // as he is told
    CHECK_FALSE (scribe::write (nets, x, "", s, [] (double p) { return p < 0.3; }, error));
    CHECK (error == "Stopped.");

    SECTION ("a corrected text is looked for where it has changed, and only there")
    {
        REQUIRE (scribe::write (nets, x, "it", s, nullptr, error));
        s.words[0].sure = 0.5f;
        s.words[2].sure = 0.25f;
        Script now;
        REQUIRE (scribe::correct (nets, x, s, "Ciao,  nonna\ns\xc3\xac", false, now, nullptr, error));
        REQUIRE (now.text() == "Ciao, nonna s\xc3\xac");
        CHECK (now.words[0].sure == 0.5f); // the same word, whatever its marks
        CHECK (now.words[1].sure == 1.0f); // written by hand
        CHECK (now.words[2].sure == 0.25f);
        CHECK (now.words[0].start == Approx (0.0));
        CHECK (now.words[1].start > now.words[0].start);
        CHECK (now.words[1].start == Approx (now.words[0].end));
        CHECK (now.words[2].start == s.words[2].start); // that window has not been heard again
        REQUIRE (scribe::correct (nets, x, s, "ciao no s\xc3\xac", true, now, nullptr, error));
        CHECK (now.words[0].sure == 1.0f); // he has read all of it
        CHECK (now.words[1].start == s.words[1].start);
        REQUIRE (scribe::correct (nets, x, s, "", false, now, nullptr, error));
        CHECK (now.words.empty());
        std::string much;
        for (int i = 0; i < 300; ++i)
            much += "ciao ";
        CHECK_FALSE (scribe::correct (nets, x, s, much, false, now, nullptr, error));
        CHECK (error.find ("more text than anybody could say") != std::string::npos);
    }
    SECTION ("the check of the installation compares the languages")
    {
        double worst = 0.0;
        REQUIRE (scribe::check (nets, std::vector<float> { -30.0f, 0.0f }, worst, error));
        CHECK (worst < 1.0e-3);
        CHECK_FALSE (scribe::check (nets, std::vector<float> { -30.0f }, worst, error));
    }
    SECTION ("without its table it says so")
    {
        std::filesystem::remove (parrot.folder / scribe::kTable);
        CHECK_FALSE (scribe::write (nets, x, "", s, nullptr, error));
        CHECK (error.find ("table of words") != std::string::npos);
    }
}

TEST_CASE ("Letters lie where a word sounds", "[large][scribe]")
{
    // Two seconds of tone, a pause of one, two of tone, all in a little noise.
    std::vector<float> x (80000);
    for (std::size_t i = 0; i < x.size(); ++i)
        x[i] = 1.0e-4f * (float) std::sin (0.9 * (double) (i * i % 1000)) + (i < 32000 || i >= 48000 ? 0.3f * (float) std::sin (0.1 * (double) i) : 0.0f);
    Script s { "it", { { "Perch\xc3\xa9", 0.0, 3.0, 0.9f }, { "\xc3\x88,", 3.0, 5.0, 1.0f }, { "\xe4\xbd\xa0", 5.0, 5.0, 0.3f } } };
    const auto l = lettersOf (s, x, 0);
    // Numbers of the laboratory for the same sound (ML/zvista/told.py, letters). p e r c h é and the gap after it: six letters in two seconds, the pause left out; "È,": a letter over two seconds, and
    // its mark at its end. The last word begins where the recording ends: it is not in it.
    const float code[] { 18, 7, 20, 5, 10, 39, 2, 38, 95, 2, 0 }, when[] { 0.17f, 0.51f, 0.85f, 1.19f, 1.53f, 1.87f, 2.21f, 4.0f, 6.0f, 6.0f, 0.0f }, last[] { 0.34f, 0.34f, 0.34f, 0.34f, 0.34f, 0.34f, 0.34f, 2.0f, 2.0f, 2.0f, 0.0f };
    for (std::size_t i = 0; i < std::size (code); ++i)
    {
        INFO (i);
        CHECK (l.code[i] == code[i]);
        CHECK (l.when[i] == Approx (when[i]).margin (1.0e-3));
        CHECK (l.last[i] == Approx (last[i]).margin (1.0e-3));
        CHECK (l.sure[i] == (i < 7 ? 0.9f : i < 10 ? 1.0f : 0.0f));
    }
    // The second window sees only what is in it, in its own time.
    s.words.push_back ({ "no", 31.0, 32.0, 1.0f });
    x.resize (40 * 16000, 0.1f);
    const auto later = lettersOf (s, x, 480000);
    CHECK (later.code[0] == 16.0);
    CHECK (later.when[0] == Approx (1.25).margin (0.02));
    CHECK (later.code[3] == 0.0);
}
