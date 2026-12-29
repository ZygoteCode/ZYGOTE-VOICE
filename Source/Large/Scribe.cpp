#include "Large/Scribe.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <set>

namespace zygote::large
{
namespace
{
constexpr int kStart = 50258, kFirstLanguage = 50259, kSay = 50360, kPlain = 50364; // marks of the network: a text begins, its languages, write it down, without marks of time
constexpr int kMost = 224;                    // pieces of text in a window
constexpr std::size_t kRow = 320, kHeard = 1500, kWidth = 1280, kLayers = 32;
constexpr std::size_t kLongest = 480000;      // samples in a window
constexpr float kNever = -std::numeric_limits<float>::infinity();
constexpr float kSurest = 0.999f; // that the scribe can be of a word; only what a person has written is certain

/** One code point of UTF-8 from `at` on; what is no UTF-8 counts byte by byte. */
char32_t letterAt (std::string_view s, std::size_t& at)
{
    const auto b = (unsigned char) s[at];
    const int more = b < 0x80 ? 0 : (b >> 5) == 6 ? 1 : (b >> 4) == 14 ? 2 : (b >> 3) == 30 ? 3 : -1;
    if (more <= 0 || at + (std::size_t) more >= s.size())
        return ++at, (char32_t) b;
    char32_t c = b & (0x3fu >> more);
    for (int i = 1; i <= more; ++i)
    {
        const auto n = (unsigned char) s[at + (std::size_t) i];
        if ((n >> 6) != 2)
            return ++at, (char32_t) b;
        c = c << 6 | (n & 0x3fu);
    }
    at += (std::size_t) more + 1;
    return c;
}

bool isSpace (char32_t c) { return c == ' ' || (c >= 9 && c <= 13) || c == 0x85 || c == 0xa0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200a) || c == 0x2028 || c == 0x2029 || c == 0x202f || c == 0x205f || c == 0x3000; }
bool isDigit (char32_t c) { return (c >= '0' && c <= '9') || c == 0xb2 || c == 0xb3 || c == 0xb9 || (c >= 0xbc && c <= 0xbe) || (c >= 0x660 && c <= 0x669) || (c >= 0x966 && c <= 0x96f) || (c >= 0xff10 && c <= 0xff19); }
bool isLetter (char32_t c)
{
    if (c < 0x80)
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
    if (c < 0xc0)
        return c == 0xaa || c == 0xb5 || c == 0xba;
    return c != 0xd7 && c != 0xf7 && ! isSpace (c) && ! isDigit (c) && ! (c >= 0x300 && c <= 0x36f) && ! (c >= 0x2010 && c <= 0x2bff) && ! (c >= 0x3001 && c <= 0x303f && c != 0x3005 && c != 0x3006) && ! (c >= 0xfe00 && c <= 0xfe6f)
           && ! (c >= 0xff01 && c <= 0xff20) && ! (c >= 0xff3b && c <= 0xff40) && ! (c >= 0xff5b && c <= 0xff65) && c < 0x1f000;
}

std::string utf8 (char32_t c)
{
    if (c < 0x80)
        return { (char) c };
    if (c < 0x800)
        return { (char) (0xc0 | c >> 6), (char) (0x80 | (c & 63)) };
    if (c < 0x10000)
        return { (char) (0xe0 | c >> 12), (char) (0x80 | (c >> 6 & 63)), (char) (0x80 | (c & 63)) };
    return { (char) (0xf0 | c >> 18), (char) (0x80 | (c >> 12 & 63)), (char) (0x80 | (c >> 6 & 63)), (char) (0x80 | (c & 63)) };
}

/** Small letters of the Latin scripts. */
char32_t small (char32_t c)
{
    if ((c >= 'A' && c <= 'Z') || (c >= 0xc0 && c <= 0xde && c != 0xd7))
        return c + 32;
    if (c == 0x178)
        return 0xff;
    if (c == 0x130)
        return 'i';
    if ((c >= 0x139 && c <= 0x148) || (c >= 0x179 && c <= 0x17e))
        return c + (c & 1);
    if ((c >= 0x100 && c <= 0x137) || (c >= 0x14a && c <= 0x177) || (c >= 0x218 && c <= 0x21b))
        return c | 1;
    return c == 0x1e9e ? 0xdf : c;
}

/** Loudness in dB, every 20 ms, over five of them. */
std::vector<double> loudness (const float* x, std::size_t samples)
{
    const auto n = std::max<std::size_t> (1, samples / kRow);
    std::vector<double> e (n, 0.0), out (n);
    for (std::size_t t = 0; t < n; ++t)
        for (std::size_t i = t * kRow; i < std::min (samples, (t + 1) * kRow); ++i)
            e[t] += (double) x[i] * x[i] / (double) kRow;
    for (std::size_t t = 0; t < n; ++t)
    {
        double s = 0.0;
        for (std::ptrdiff_t k = -2; k <= 2; ++k)
            s += e[(std::size_t) std::clamp<std::ptrdiff_t> ((std::ptrdiff_t) t + k, 0, (std::ptrdiff_t) n - 1)] / 5.0;
        out[t] = s;
    }
    return out;
}

double quantile (std::vector<double> v, double q)
{
    std::sort (v.begin(), v.end());
    const double p = q * (double) (v.size() - 1);
    const auto i = (std::size_t) p;
    return v[i] + (i + 1 < v.size() ? (p - (double) i) * (v[i + 1] - v[i]) : 0.0);
}

/** Without a common part -> the logarithm of a probability. */
void toLogarithms (std::vector<float>& v)
{
    const float top = *std::max_element (v.begin(), v.end());
    double sum = 0.0;
    for (const auto f : v)
        sum += std::exp ((double) f - top);
    const auto less = (float) (top + std::log (sum));
    for (auto& f : v)
        f -= less;
}

/** The writing half of the network with the memory of one window. */
class Hand
{
public:
    bool open (LargeNets& nets, std::string& error)
    {
        opening = nets.open (scribe::kNets[1], {}, error);
        hand = opening != nullptr ? nets.open (scribe::kNets[2], {}, error) : nullptr;
        if (hand == nullptr)
            return false;
        for (std::size_t i = 0; i < 2 * kLayers; ++i)
            if (own.push_back (hand->blank (2 + i, error)); own.back() == nullptr)
                return false;
        return true;
    }

    /** Another window, and nothing written yet. */
    bool listen (const std::vector<float>& heard, std::string& error)
    {
        Memory asked;
        std::vector<Array> nothing;
        if (! opening->run ({ { { 1, (std::int64_t) kHeard, (std::int64_t) kWidth }, heard } }, { 0, 2 * kLayers, false }, asked, nothing, error))
            return false;
        memory = own;
        memory.insert (memory.end(), asked.begin(), asked.end());
        place = 0;
        return true;
    }

    /** One piece more; then `next` says how likely every piece is that may follow it, and `look` where in the sound it is looked for. */
    bool step (int piece, std::string& error)
    {
        if (! hand->run ({ { { 1, 1 }, { (float) piece } }, { { 1, 1 }, { (float) place } } }, { 2, (place == 0 ? 4 : 2) * kLayers, true }, memory, answers, error))
            return false;
        ++place;
        if (answers[0].data.size() == (std::size_t) scribe::kPieces && answers[1].data.size() == kHeard)
            return true;
        error = "The scribe answers in another shape.";
        return false;
    }
    [[nodiscard]] const std::vector<float>& next() const { return answers[0].data; }
    [[nodiscard]] const std::vector<float>& look() const { return answers[1].data; }

private:
    std::unique_ptr<Network> opening, hand;
    Memory own, memory;
    std::vector<Array> answers;
    int place = 0;
};

struct Written
{
    std::vector<int> pieces;
    std::vector<float> sure;  // of every piece
    std::vector<float> looks; // rows of kHeard: one for every piece, and one for the end
    double mean = 0.0;        // of the logarithm of the probability, marks of time included
};

/** warm: 0: the likeliest piece at every step. */
bool writeWindow (Hand& hand, int language, const Speller& speller, double warm, std::mt19937& dice, Written& out, const std::function<bool()>& going, std::string& error)
{
    out = {};
    for (const int p : { kStart, kFirstLanguage + language, kSay })
        if (! hand.step (p, error))
            return false;
    std::vector<int> all;
    double total = 0.0;
    int count = 0;
    std::vector<float> next, look;
    for (int step = 0; step < kMost; ++step)
    {
        next = hand.next();
        scribe::rules (next, all, speller);
        toLogarithms (next);
        std::size_t best = (std::size_t) (std::max_element (next.begin(), next.end()) - next.begin());
        if (warm > 0.0)
        {
            std::vector<double> p (next.size());
            std::transform (next.begin(), next.end(), p.begin(), [&] (float l) { return std::exp ((double) l / warm); });
            best = (std::size_t) std::discrete_distribution<int> (p.begin(), p.end()) (dice);
        }
        total += next[best];
        ++count;
        look = hand.look();
        if ((int) best == scribe::kEnd)
            break;
        all.push_back ((int) best);
        if ((int) best < scribe::kEnd)
        {
            out.pieces.push_back ((int) best);
            out.sure.push_back (std::exp (next[best]));
            out.looks.insert (out.looks.end(), look.begin(), look.end());
        }
        if (! going())
            return error = "Stopped.", false;
        if (! hand.step ((int) best, error))
            return false;
    }
    out.looks.insert (out.looks.end(), look.begin(), look.end());
    out.mean = total / count;
    return true;
}

/** Pieces with their looks -> words with their times. Each look is held against the mean of all pieces at that moment, so that a place where everybody looks (a noise, the end) tells nothing. */
std::vector<SpokenWord> wordsOf (const Written& w, const Speller& speller, double from, double seconds)
{
    const auto n = w.pieces.size(), rows = n + 1;
    if (n == 0)
        return {};
    const int m = std::clamp ((int) std::ceil (seconds * 50.0), 1, (int) kHeard);
    std::vector<float> cost (rows * (std::size_t) m);
    for (std::size_t r = 0; r < rows; ++r)
    {
        const float* l = w.looks.data() + r * kHeard;
        const double sum = std::accumulate (l, l + m, 0.0) + 1.0e-9;
        for (int t = 0; t < m; ++t)
            cost[r * (std::size_t) m + (std::size_t) t] = (float) (l[t] / sum);
    }
    for (int t = 0; t < m; ++t)
    {
        double mean = 0.0, square = 0.0;
        for (std::size_t r = 0; r < rows; ++r)
            mean += cost[r * (std::size_t) m + (std::size_t) t] / (double) rows;
        for (std::size_t r = 0; r < rows; ++r)
            square += std::pow (cost[r * (std::size_t) m + (std::size_t) t] - mean, 2.0) / (double) rows;
        for (std::size_t r = 0; r < rows; ++r)
        {
            auto& c = cost[r * (std::size_t) m + (std::size_t) t];
            c = (float) (-(c - mean) / (std::sqrt (square) + 1.0e-9));
        }
    }
    const auto first = scribe::cheapestWay (cost, (int) rows, m);
    std::vector<SpokenWord> out;
    std::size_t k = 0;
    for (const auto& g : speller.groups (w.pieces))
    {
        auto text = speller.text (g);
        while (! text.empty() && text.front() == ' ')
            text.erase (text.begin());
        while (! text.empty() && text.back() == ' ')
            text.pop_back();
        if (! text.empty())
            out.push_back ({ text, from + first[k] / 50.0, from + first[k + g.size()] / 50.0, std::min (kSurest, *std::min_element (w.sure.begin() + (std::ptrdiff_t) k, w.sure.begin() + (std::ptrdiff_t) (k + g.size()))) });
        k += g.size();
    }
    return out;
}

/** What is heard in every window: 1500 rows of 1280 numbers each. */
bool hearWindows (LargeNets& nets, const std::vector<float>& x, const std::vector<std::pair<std::size_t, std::size_t>>& windows, const std::vector<bool>& wanted, std::vector<std::vector<float>>& heard, const std::function<bool (double)>& going, std::string& error)
{
    const auto ear = nets.open (scribe::kNets[0], {}, error);
    if (ear == nullptr)
        return false;
    heard.assign (windows.size(), {});
    std::vector<Array> y;
    for (std::size_t w = 0; w < windows.size(); ++w)
    {
        if (! wanted[w])
            continue;
        const std::vector<float> piece (x.begin() + (std::ptrdiff_t) windows[w].first, x.begin() + (std::ptrdiff_t) windows[w].second);
        const auto mel = melForWords (piece, 0, 128);
        Array in { { 1, 128, 3000 }, std::vector<float> (128 * 3000) };
        for (std::size_t t = 0; t < 3000; ++t)
            for (std::size_t b = 0; b < 128; ++b)
                in.data[b * 3000 + t] = mel.rows[t * 128 + b];
        if (! ear->run ({ in }, y, error))
            return false;
        if (y.empty() || y[0].data.size() != kHeard * kWidth)
        {
            error = "The scribe hears in another shape.";
            return false;
        }
        heard[w] = std::move (y[0].data);
        if (! going ((double) (w + 1) / (double) windows.size()))
            return error = "Stopped.", false;
    }
    return true;
}

std::shared_ptr<const Speller> tableOf (const LargeNets& nets, std::string& error)
{
    const auto raw = nets.beside (scribe::kTable);
    auto s = Speller::read ({ raw.data(), raw.size() });
    if (s == nullptr)
        error = "The table of words of the scribe is missing or damaged.";
    return s;
}

/** How likely each language is, the logarithm. The hand has just begun to listen. */
bool tongues (Hand& hand, const Speller& speller, std::vector<float>& out, std::string& error)
{
    if (! hand.step (kStart, error))
        return false;
    out.assign (hand.next().begin() + kFirstLanguage, hand.next().begin() + kFirstLanguage + (std::ptrdiff_t) speller.languages().size());
    toLogarithms (out);
    return true;
}

/** Languages that are written without spaces: there every letter counts as a word. */
bool dense (std::string_view language) { return language == "zh" || language == "ja" || language == "yue" || language == "th" || language == "lo" || language == "my"; }

std::vector<std::string> split (std::string_view text, bool letters = false)
{
    std::vector<std::string> out;
    std::string word;
    for (std::size_t at = 0; at < text.size();)
    {
        const auto c = letterAt (text, at);
        if ((isSpace (c) || (letters && c >= 0xe00 && isLetter (c))) && ! word.empty())
            out.push_back (std::exchange (word, {}));
        if (! isSpace (c))
            word += utf8 (c);
    }
    if (! word.empty())
        out.push_back (word);
    return out;
}

/** Only its letters, small. */
std::string bare (std::string_view word)
{
    std::string out;
    for (std::size_t at = 0; at < word.size();)
        if (const auto c = letterAt (word, at); isLetter (c) || isDigit (c))
            out += utf8 (small (c));
    return out;
}
} // namespace

std::string Script::text() const
{
    std::string out;
    for (const auto& w : words)
        out += (out.empty() || dense (language) ? "" : " ") + w.text;
    return out;
}

bool Script::operator== (const Script& o) const
{
    return language == o.language && std::equal (words.begin(), words.end(), o.words.begin(), o.words.end(), [] (const SpokenWord& a, const SpokenWord& b) { return a.text == b.text && a.start == b.start && a.end == b.end && a.sure == b.sure; });
}

// ---- pieces of text ----------------------------------------------------------------------------------------

std::shared_ptr<const Speller> Speller::read (std::span<const char> table)
{
    constexpr std::string_view kFirstLine = "zygote words 1\n";
    std::size_t at = 0;
    const auto take = [&] (std::size_t n) -> const char* {
        if (table.size() - at < n)
            return nullptr;
        at += n;
        return table.data() + at - n;
    };
    const auto count = [&] (std::uint32_t most) -> std::uint32_t {
        std::uint32_t n = 0;
        const auto* p = take (4);
        if (p != nullptr)
            std::memcpy (&n, p, 4);
        return n <= most ? n : 0;
    };
    const auto* head = take (kFirstLine.size());
    if (head == nullptr || std::string_view (head, kFirstLine.size()) != kFirstLine)
        return nullptr;
    auto s = std::make_shared<Speller>();
    const auto n = count (65535);
    for (std::uint32_t i = 0; i < n; ++i)
    {
        const auto* length = take (1);
        const auto* text = length != nullptr ? take ((unsigned char) *length) : nullptr;
        if (text == nullptr)
            return nullptr;
        s->bytes.emplace_back (text, (std::size_t) (unsigned char) *length);
        s->known.emplace (s->bytes.back(), (int) i);
    }
    const auto pairs = count (1 << 20);
    for (std::uint32_t i = 0; i < pairs; ++i)
    {
        std::array<std::uint16_t, 2> two {};
        const auto* p = take (4);
        if (p == nullptr)
            return nullptr;
        std::memcpy (two.data(), p, 4);
        if (two[0] >= n || two[1] >= n)
            return nullptr;
        s->rank.emplace ((std::uint32_t) two[0] << 16 | two[1], (int) i);
    }
    const auto all = count (1 << 20);
    const auto* bits = take ((all + 7) / 8);
    if (n == 0 || pairs == 0 || all == 0 || bits == nullptr)
        return nullptr;
    for (std::uint32_t i = 0; i < all; ++i)
        s->banned.push_back ((bits[i / 8] >> (i % 8) & 1) != 0);
    const auto letters = count (4096);
    const auto* names = take (letters);
    if (names == nullptr)
        return nullptr;
    s->tongues = split ({ names, letters });
    return s->tongues.empty() ? nullptr : s;
}

std::string Speller::text (std::span<const int> pieces) const
{
    std::string out;
    for (const int p : pieces)
        if (p >= 0 && (std::size_t) p < bytes.size())
            out += bytes[(std::size_t) p];
    return out;
}

int Speller::language (std::string_view name) const noexcept
{
    const auto i = std::find (tongues.begin(), tongues.end(), name);
    return i == tongues.end() ? -1 : (int) (i - tongues.begin());
}

std::vector<int> Speller::pieces (std::string_view text) const
{
    // Where the parts are cut: a space goes with what follows it; letters, digits and marks stay apart, and so do the English 's, 't, 're, 've, 'm, 'll, 'd.
    struct One
    {
        std::size_t at, end;
        int kind; // 0 space, 1 letter, 2 digit, 3 mark
    };
    std::vector<One> c;
    for (std::size_t at = 0; at < text.size();)
    {
        const auto from = at;
        const auto l = letterAt (text, at);
        c.push_back ({ from, at, isSpace (l) ? 0 : isLetter (l) ? 1 : isDigit (l) ? 2 : 3 });
    }
    std::vector<std::string_view> parts;
    for (std::size_t i = 0; i < c.size();)
    {
        std::size_t e = i;
        for (const std::string_view s : { "'s", "'t", "'re", "'ve", "'m", "'ll", "'d" })
            if (e == i && text.substr (c[i].at, s.size()) == s)
                e = i + s.size();
        if (e == i)
        {
            const auto j = i + (text[c[i].at] == ' ' && i + 1 < c.size() && c[i + 1].kind != 0 ? 1u : 0u);
            for (e = j + 1; e < c.size() && c[e].kind == c[j].kind; ++e) {}
            if (c[j].kind == 0 && e < c.size() && e - i > 1)
                --e; // the last space goes with the next word
        }
        parts.push_back (text.substr (c[i].at, c[e - 1].end - c[i].at));
        i = e;
    }
    std::vector<int> out;
    for (const auto part : parts)
    {
        std::vector<int> p;
        for (const char b : part)
            if (const auto k = known.find (std::string (1, b)); k != known.end())
                p.push_back (k->second);
        while (p.size() > 1)
        {
            int best = std::numeric_limits<int>::max();
            std::uint32_t pair = 0;
            for (std::size_t i = 0; i + 1 < p.size(); ++i)
                if (const auto r = rank.find ((std::uint32_t) p[i] << 16 | (std::uint32_t) p[i + 1]); r != rank.end() && r->second < best)
                {
                    best = r->second;
                    pair = r->first;
                }
            const auto made = best == std::numeric_limits<int>::max() ? known.end() : known.find (bytes[pair >> 16] + bytes[pair & 0xffffu]);
            if (made == known.end())
                break;
            std::vector<int> fewer;
            for (std::size_t i = 0; i < p.size(); ++i)
                if (i + 1 < p.size() && ((std::uint32_t) p[i] << 16 | (std::uint32_t) p[i + 1]) == pair)
                {
                    fewer.push_back (made->second);
                    ++i;
                }
                else
                    fewer.push_back (p[i]);
            p = std::move (fewer);
        }
        out.insert (out.end(), p.begin(), p.end());
    }
    return out;
}

std::vector<std::vector<int>> Speller::groups (std::span<const int> pieces) const
{
    // A letter of other scripts may be cut into two pieces.
    const auto whole = [] (const std::string& s) {
        for (std::size_t i = 0; i < s.size();)
        {
            const auto b = (unsigned char) s[i];
            const std::size_t n = b < 0x80 ? 1 : (b >> 5) == 6 ? 2 : (b >> 4) == 14 ? 3 : (b >> 3) == 30 ? 4 : 0;
            if (n == 0 || i + n > s.size())
                return false;
            for (std::size_t k = 1; k < n; ++k)
                if (((unsigned char) s[i + k] >> 6) != 2)
                    return false;
            i += n;
        }
        return true;
    };
    // The first byte of a letter that is a word or a syllable by itself: Chinese, Japanese, Korean, Thai. (0xe2 begins dashes and quotation marks.)
    const auto apart = [] (const std::string& s) { return ! s.empty() && (unsigned char) s[0] >= 0xe0 && (unsigned char) s[0] != 0xe2; };
    std::vector<std::vector<int>> out;
    std::string now;
    for (const int p : pieces)
    {
        const auto& b = bytes[(std::size_t) std::clamp (p, 0, (int) bytes.size() - 1)];
        if (out.empty() || (whole (now) && now != " " && ((! b.empty() && b[0] == ' ') || apart (b))))
        {
            out.emplace_back();
            now.clear();
        }
        out.back().push_back (p);
        now += b;
    }
    return out;
}

// ---- writing -----------------------------------------------------------------------------------------------

std::vector<std::pair<std::size_t, std::size_t>> scribe::cuts (const std::vector<float>& x)
{
    constexpr std::size_t kMostRows = 29 * 50, kLeastRows = 20 * 50;
    const auto e = loudness (x.data(), x.size());
    std::vector<std::size_t> at { 0 };
    while (e.size() - at.back() > kMostRows)
        at.push_back ((std::size_t) (std::min_element (e.begin() + (std::ptrdiff_t) (at.back() + kLeastRows), e.begin() + (std::ptrdiff_t) (at.back() + kMostRows)) - e.begin()));
    std::vector<std::pair<std::size_t, std::size_t>> out;
    for (std::size_t i = 0; i < at.size(); ++i)
        out.emplace_back (at[i] * kRow, i + 1 < at.size() ? at[i + 1] * kRow : x.size());
    return out;
}

void scribe::rules (std::vector<float>& next, std::span<const int> written, const Speller& speller)
{
    const auto shut = [&next] (int from, int to) { std::fill (next.begin() + from, next.begin() + to, kNever); };
    for (int i = 0; i < kPieces; ++i)
        if (speller.never (i))
            next[(std::size_t) i] = kNever;
    const auto n = written.size();
    if (n == 0) // the first thing is a mark of time, within a second
    {
        shut (0, kMarks);
        shut (kMarks + 51, kPieces);
        return;
    }
    // Marks come in pairs, but for the one before the end; and they never go back.
    const bool last = written[n - 1] >= kMarks, before = n < 2 || written[n - 2] >= kMarks;
    if (last && before)
        shut (kMarks, kPieces);
    else if (last)
        shut (0, kEnd);
    const int latest = *std::max_element (written.begin(), written.end());
    if (latest >= kMarks)
        shut (kMarks, std::min (kPieces, last && ! before ? latest : latest + 1));
    // When a mark is likelier than any piece of text, a mark it is.
    float text = kNever, top = kNever;
    for (int i = 0; i < kPieces; ++i)
        (i < kMarks ? text : top) = std::max (i < kMarks ? text : top, next[(std::size_t) i]);
    if (top == kNever)
        return;
    double sum = 0.0;
    for (int i = kMarks; i < kPieces; ++i)
        sum += std::exp ((double) next[(std::size_t) i] - top);
    if (top + std::log (sum) > text)
        shut (0, kMarks);
}

std::vector<int> scribe::cheapestWay (const std::vector<float>& cost, int pieces, int moments)
{
    const auto n = (std::size_t) pieces, m = (std::size_t) moments;
    std::vector<int> out (n, 0);
    if (m < n)
    {
        for (std::size_t i = 0; i < n; ++i)
            out[i] = (int) std::min (i * m / std::max<std::size_t> (1, n), m > 0 ? m - 1 : 0);
        return out;
    }
    constexpr double kFar = 1.0e30;
    std::vector<double> best (m);
    std::vector<int> came (n * m, 0);
    for (std::size_t t = 0; t < m; ++t)
        best[t] = cost[t] + (t > 0 ? best[t - 1] : 0.0);
    for (std::size_t i = 1; i < n; ++i)
    {
        double enter = kFar, sum = 0.0, was = kFar; // the cheapest way into this piece so far, without what the piece itself has cost before
        int first = 0;
        for (std::size_t t = 0; t < m; ++t)
        {
            const double here = was >= kFar ? kFar : was - sum;
            if (here <= enter)
            {
                enter = here;
                first = (int) t;
            }
            was = best[t];
            sum += cost[i * m + t];
            best[t] = enter >= kFar ? kFar : enter + sum;
            came[i * m + t] = first;
        }
    }
    int t = (int) m - 1;
    for (std::size_t i = n - 1; i > 0; --i)
    {
        out[i] = came[i * m + (std::size_t) t];
        t = out[i] - 1;
    }
    return out;
}

bool scribe::lost (std::span<const int> pieces, double mean)
{
    if (mean < -1.0)
        return true;
    if (pieces.size() < 12)
        return false;
    std::set<std::array<int, 4>> seen;
    for (std::size_t i = 0; i + 3 < pieces.size(); ++i)
        seen.insert ({ pieces[i], pieces[i + 1], pieces[i + 2], pieces[i + 3] });
    return (double) seen.size() < 0.42 * (double) (pieces.size() - 3);
}

std::size_t scribe::once (std::span<const int> pieces)
{
    std::set<std::array<int, 4>> seen;
    for (std::size_t i = 0; i + 3 < pieces.size(); ++i)
        if (! seen.insert ({ pieces[i], pieces[i + 1], pieces[i + 2], pieces[i + 3] }).second)
            return i;
    return pieces.size();
}

bool scribe::write (LargeNets& nets, const std::vector<float>& x, const std::string& language, Script& out, const Progress& progress, std::string& error)
{
    out = {};
    const auto speller = tableOf (nets, error);
    if (speller == nullptr)
        return false;
    const auto windows = cuts (x);
    std::vector<std::vector<float>> heard;
    const auto going = [&progress] (double p) { return ! progress || progress (p); };
    if (! hearWindows (nets, x, windows, std::vector<bool> (windows.size(), true), heard, [&going] (double p) { return going (0.25 * p); }, error))
        return false;
    Hand hand;
    if (! hand.open (nets, error))
        return false;
    int tongue = speller->language (language);
    if (tongue < 0)
    {
        std::vector<double> votes (speller->languages().size(), 0.0);
        std::vector<float> l;
        for (const auto& h : heard)
        {
            if (! hand.listen (h, error) || ! tongues (hand, *speller, l, error))
                return false;
            for (std::size_t i = 0; i < votes.size(); ++i)
                votes[i] += l[i];
        }
        tongue = (int) (std::max_element (votes.begin(), votes.end()) - votes.begin());
    }
    out.language = speller->languages()[(std::size_t) tongue];
    std::mt19937 dice (1);
    for (std::size_t w = 0; w < windows.size(); ++w)
    {
        const double seconds = (double) (windows[w].second - windows[w].first) / 16000.0;
        int done = 0;
        const auto still = [&] { return going (0.25 + 0.75 * ((double) w + std::min (0.95, ++done / (6.0 * seconds + 8.0))) / (double) windows.size()); }; // people say about six pieces a second
        Written best, other;
        if (! hand.listen (heard[w], error) || ! writeWindow (hand, tongue, *speller, 0.0, dice, best, still, error))
            return false;
        for (const double warm : { 0.2, 0.4, 0.6 }) // it has lost its way: not always the likeliest piece, as OpenAI does
        {
            if (! lost (best.pieces, best.mean))
                break;
            if (! hand.listen (heard[w], error) || ! writeWindow (hand, tongue, *speller, warm, dice, other, still, error))
                return false;
            if (! lost (other.pieces, other.mean) || once (other.pieces) > once (best.pieces))
                best = std::move (other);
        }
        if (const auto n = once (best.pieces); n < best.pieces.size() && lost (best.pieces, 0.0)) // nothing has helped: what it says again and again is not in the sound
        {
            best.looks.erase (best.looks.begin() + (std::ptrdiff_t) (n * kHeard), best.looks.end() - (std::ptrdiff_t) kHeard);
            best.pieces.resize (n);
            best.sure.resize (n);
        }
        for (auto& word : wordsOf (best, *speller, (double) windows[w].first / 16000.0, seconds))
            out.words.push_back (std::move (word));
    }
    return going (1.0) || (error = "Stopped.", false);
}

// ---- correcting --------------------------------------------------------------------------------------------

std::vector<int> scribe::sameWords (const std::vector<std::string>& before, const std::vector<std::string>& now)
{
    // The longest common part of both, from the ends inwards.
    const auto n = now.size(), m = before.size();
    std::vector<int> out (n, -1);
    std::vector<std::string> a (n), b (m);
    std::transform (now.begin(), now.end(), a.begin(), [] (const auto& s) { return bare (s); });
    std::transform (before.begin(), before.end(), b.begin(), [] (const auto& s) { return bare (s); });
    std::size_t first = 0, last = 0;
    while (first < std::min (n, m) && a[first] == b[first])
    {
        out[first] = (int) first;
        ++first;
    }
    while (last < std::min (n, m) - first && a[n - 1 - last] == b[m - 1 - last])
    {
        out[n - 1 - last] = (int) (m - 1 - last);
        ++last;
    }
    const auto rows = n - first - last, columns = m - first - last;
    if (rows == 0 || columns == 0 || rows * columns > 40000000)
        return out;
    std::vector<std::uint16_t> length ((rows + 1) * (columns + 1), 0);
    const auto at = [columns] (std::size_t i, std::size_t j) { return i * (columns + 1) + j; };
    for (std::size_t i = rows; i-- > 0;)
        for (std::size_t j = columns; j-- > 0;)
            length[at (i, j)] = a[first + i] == b[first + j] ? (std::uint16_t) (length[at (i + 1, j + 1)] + 1) : std::max (length[at (i + 1, j)], length[at (i, j + 1)]);
    for (std::size_t i = 0, j = 0; i < rows && j < columns;)
        if (a[first + i] == b[first + j])
            out[first + i++] = (int) (first + j++);
        else if (length[at (i + 1, j)] >= length[at (i, j + 1)])
            ++i;
        else
            ++j;
    return out;
}

bool scribe::correct (LargeNets& nets, const std::vector<float>& x, const Script& before, std::string_view text, bool certain, Script& out, const Progress& progress, std::string& error)
{
    const auto speller = tableOf (nets, error);
    if (speller == nullptr)
        return false;
    const auto going = [&progress] (double p) { return ! progress || progress (p); };
    const bool letters = dense (before.language);
    const auto now = split (text, letters);
    std::vector<std::string> was;
    for (const auto& w : before.words)
        was.push_back (w.text);
    const auto same = sameWords (was, now);
    out = { before.language.empty() ? "en" : before.language, {} };
    // Where a new word is roughly: between the words around it that were there before.
    const auto windows = cuts (x);
    const double whole = (double) x.size() / 16000.0;
    std::vector<double> middle (now.size(), -1.0);
    for (std::size_t i = 0; i < now.size(); ++i)
        if (same[i] >= 0)
            middle[i] = 0.5 * (before.words[(std::size_t) same[i]].start + before.words[(std::size_t) same[i]].end);
    for (std::size_t i = 0; i < now.size();)
        if (middle[i] >= 0.0)
            ++i;
        else
        {
            std::size_t e = i;
            while (e < now.size() && same[e] < 0)
                ++e;
            const double a = i > 0 ? before.words[(std::size_t) same[i - 1]].end : 0.0, b = e < now.size() ? before.words[(std::size_t) same[e]].start : whole;
            for (const auto from = i; i < e; ++i)
                middle[i] = a + (std::max (b, a) - a) * ((double) (i - from) + 0.5) / (double) (e - from);
        }
    std::vector<std::vector<std::size_t>> in (windows.size());
    std::vector<bool> changed (windows.size(), false);
    std::vector<int> old (windows.size(), 0);
    const auto windowOf = [&windows] (double t) {
        std::size_t w = 0;
        while (w + 1 < windows.size() && t * 16000.0 >= (double) windows[w].second)
            ++w;
        return w;
    };
    for (const auto& w : before.words)
        ++old[windowOf (0.5 * (w.start + w.end))];
    for (std::size_t i = 0; i < now.size(); ++i)
    {
        const auto w = windowOf (middle[i]);
        in[w].push_back (i);
        changed[w] = changed[w] || same[i] < 0;
    }
    for (std::size_t w = 0; w < windows.size(); ++w)
        changed[w] = (changed[w] || (int) in[w].size() != old[w]) && ! in[w].empty();
    Hand hand;
    std::vector<std::vector<float>> heard;
    const bool any = std::find (changed.begin(), changed.end(), true) != changed.end();
    if (any && (! hearWindows (nets, x, windows, changed, heard, [&going] (double p) { return going (0.4 * p); }, error) || ! hand.open (nets, error)))
        return false;
    const int tongue = std::max (0, speller->language (out.language));
    for (std::size_t w = 0; w < windows.size(); ++w)
    {
        const auto sureOf = [&] (std::size_t i) { return certain || same[i] < 0 ? 1.0f : before.words[(std::size_t) same[i]].sure; };
        if (! changed[w])
        {
            for (const auto i : in[w])
            {
                auto word = before.words[(std::size_t) same[i]];
                word.text = now[i];
                word.sure = sureOf (i);
                out.words.push_back (std::move (word));
            }
            continue;
        }
        Written written;
        std::vector<std::size_t> lengths; // pieces of every word
        for (const auto i : in[w])
        {
            const auto p = speller->pieces (letters ? now[i] : " " + now[i]);
            lengths.push_back (p.size());
            written.pieces.insert (written.pieces.end(), p.begin(), p.end());
        }
        if (written.pieces.size() > (std::size_t) kMost - 1)
        {
            error = "There is more text than anybody could say between " + std::to_string ((int) (windows[w].first / 16000)) + " and " + std::to_string ((int) (windows[w].second / 16000)) + " seconds.";
            return false;
        }
        if (! hand.listen (heard[w], error))
            return false;
        for (const int p : { kStart, kFirstLanguage + tongue, kSay, kPlain })
            if (! hand.step (p, error))
                return false;
        for (const int p : written.pieces)
        {
            written.sure.push_back (1.0f);
            written.looks.insert (written.looks.end(), hand.look().begin(), hand.look().end());
            if (! hand.step (p, error))
                return false;
        }
        written.looks.insert (written.looks.end(), hand.look().begin(), hand.look().end());
        // The words are those that were written, whatever the groups of pieces are.
        const double from = (double) windows[w].first / 16000.0;
        const auto parts = wordsOf (written, *speller, from, (double) (windows[w].second - windows[w].first) / 16000.0);
        const auto groups = speller->groups (written.pieces);
        std::vector<double> starts;
        for (std::size_t g = 0, k = 0; g < groups.size() && k < parts.size(); ++g, ++k)
            for (std::size_t j = 0; j < groups[g].size(); ++j)
                starts.push_back (parts[k].start + (parts[k].end - parts[k].start) * (double) j / (double) groups[g].size());
        starts.resize (written.pieces.size() + 1, parts.empty() ? from : parts.back().end);
        for (std::size_t k = 0, at = 0; k < in[w].size(); at += lengths[k++])
            out.words.push_back ({ now[in[w][k]], starts[at], starts[at + lengths[k]], sureOf (in[w][k]) });
        if (! going (0.4 + 0.6 * (double) (w + 1) / (double) windows.size()))
            return error = "Stopped.", false;
    }
    return true;
}

bool scribe::check (LargeNets& nets, std::span<const float> wanted, double& worst, std::string& error)
{
    const auto speller = tableOf (nets, error);
    if (speller == nullptr)
        return false;
    constexpr double kTurn = 6.283185307179586;
    std::vector<float> x (48000), l;
    for (std::size_t i = 0; i < x.size(); ++i)
    {
        const double t = (double) i / 16000.0, p = kTurn * (140.0 * t + 6.0 * std::sin (kTurn * 0.7 * t));
        double v = 0.0;
        for (int k = 1; k < 30; ++k)
            v += std::sin (k * p) / k * std::exp (-std::pow ((k * 140.0 - 700.0) / 900.0, 2.0));
        x[i] = (float) (0.2 * v * (0.6 + 0.4 * std::sin (kTurn * 3.0 * t)));
    }
    std::vector<std::vector<float>> heard;
    if (! hearWindows (nets, x, { { 0, x.size() } }, { true }, heard, [] (double) { return true; }, error))
        return false;
    Hand hand;
    if (! hand.open (nets, error) || ! hand.listen (heard[0], error) || ! tongues (hand, *speller, l, error))
        return false;
    if (l.size() != wanted.size())
    {
        error = "The check of the scribe is damaged.";
        return false;
    }
    worst = 0.0;
    for (std::size_t i = 0; i < l.size(); ++i)
        worst = std::isfinite (l[i]) ? std::max (worst, std::abs ((double) l[i] - wanted[i])) : 1.0e9;
    return true;
}

// ---- letters -----------------------------------------------------------------------------------------------

Letters lettersOf (const Script& script, const std::vector<float>& x, std::size_t from)
{
    // The letters that the ear has learnt, in the order of the laboratory: 0 is nothing, 1 a letter of another script.
    static const std::u32string kKnown = U" abcdefghijklmnopqrstuvwxyz'\u00e0\u00e1\u00e2\u00e3\u00e4\u00e5\u00e6\u00e7\u00e8\u00e9\u00ea\u00eb\u00ec\u00ed\u00ee\u00ef\u00f0\u00f1\u00f2\u00f3\u00f4\u00f5\u00f6\u00f8\u00f9\u00fa\u00fb\u00fc\u00fd\u00fe\u00ff\u0153\u00df"
                                         U"\u0101\u0103\u0105\u0107\u010d\u010f\u0111\u0113\u0119\u011b\u011f\u012b\u0131\u0142\u0144\u0148\u0151\u0159\u015b\u015f\u0161\u0163\u0165\u016b\u016f\u0171\u017a\u017c\u017e\u0219\u021b.,;:!?-\u2026";
    const auto codeOf = [] (char32_t c) {
        c = c == 0x2019 || c == 0x2018 ? U'\'' : c == 0x2013 || c == 0x2014 ? U'-' : c == 0xbf ? U'?' : c == 0xa1 ? U'!' : small (c);
        if (const auto i = kKnown.find (c); i != std::u32string::npos)
            return (int) i + 2;
        return isLetter (c) ? 1 : 0;
    };
    const int space = codeOf (' '), mark = codeOf ('.');
    Letters out;
    for (auto* v : { &out.code, &out.when, &out.last, &out.sure })
        v->assign (Letters::kMost, 0.0f);
    const auto samples = from < x.size() ? std::min (kLongest, x.size() - from) : 0;
    if (samples < kRow)
        return out;
    auto e = loudness (x.data() + from, samples);
    for (auto& v : e)
        v = 10.0 * std::log10 (v + 1.0e-10);
    const double floor = quantile (e, 0.1) + 3.0, begins = (double) from / 16000.0, length = (double) samples / 16000.0;
    std::size_t k = 0;
    for (const auto& w : script.words)
    {
        const double start = w.start - begins, end = w.end - begins, middle = 0.5 * (start + end);
        if (middle < 0.0 || middle >= length)
            continue;
        std::vector<int> s;
        for (std::size_t at = 0; at < w.text.size();)
            if (const int c = codeOf (letterAt (w.text, at)); c > 0)
                s.push_back (c);
        if (s.empty() || k + s.size() + 1 > Letters::kMost)
            continue;
        // A word lasts until the next one begins, pause and all, and now and then the first sound of the next one is in it too: its letters lie on the longest stretch that sounds, closures of up to a
        // fifth of a second in it.
        const auto first = (std::size_t) std::clamp (std::floor (start * 50.0), 0.0, (double) (e.size() - 1)), stop = std::clamp<std::size_t> ((std::size_t) std::max (0.0, std::ceil (end * 50.0)), first + 1, e.size());
        const double top = *std::max_element (e.begin() + (std::ptrdiff_t) first, e.begin() + (std::ptrdiff_t) stop), least = std::max (top - 25.0, std::min (floor, top - 1.0));
        std::size_t a = first, b = first, begin = stop, until = stop; // the longest stretch, and the one at hand
        bool any = false;
        for (std::size_t t = first; t < stop; ++t)
            if (e[t] > least)
            {
                if (begin == stop || t - until > 10)
                    begin = t;
                until = t;
                if (! any || until - begin > b - a)
                {
                    a = begin;
                    b = until;
                    any = true;
                }
            }
        const auto n = std::max<std::ptrdiff_t> (1, std::count_if (s.begin(), s.end(), [mark] (int c) { return c < mark; }));
        const double d = (double) (b + 1 - a) / 50.0 / (double) n;
        s.push_back (space);
        for (std::size_t i = 0; i < s.size(); ++i, ++k)
        {
            out.code[k] = (float) s[i];
            out.when[k] = (float) ((double) a / 50.0 + ((double) std::min<std::ptrdiff_t> ((std::ptrdiff_t) i, n) + 0.5) * d);
            out.last[k] = (float) d;
            out.sure[k] = w.sure;
        }
    }
    return out;
}
} // namespace zygote::large
