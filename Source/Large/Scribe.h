#pragma once

#include "Large/LargeNets.h"

#include <span>
#include <string_view>

namespace zygote::large
{
/** A word of a recording: when it is said (seconds), and how sure whoever has written it down is of it, 0 to 1. What a person has written is certain: 1. */
struct SpokenWord
{
    std::string text; // UTF-8, with the marks that follow it
    double start = 0.0, end = 0.0;
    float sure = 1.0f;
};

/** What is said in a recording. */
struct Script
{
    std::string language; // "it", "en", ..
    std::vector<SpokenWord> words;
    [[nodiscard]] std::string text() const;
    [[nodiscard]] bool operator== (const Script& o) const;
};

/** Text as the pieces that Whisper knows: its table of bytes, the byte pairs that make larger pieces of small ones, which pieces it never writes, and its languages (scribe.words). */
class Speller
{
public:
    /** Null: the table is damaged. */
    [[nodiscard]] static std::shared_ptr<const Speller> read (std::span<const char> table);
    [[nodiscard]] std::string text (std::span<const int> pieces) const;
    [[nodiscard]] std::vector<int> pieces (std::string_view text) const;
    [[nodiscard]] bool never (int piece) const noexcept { return (std::size_t) piece < banned.size() && banned[(std::size_t) piece]; }
    [[nodiscard]] const std::vector<std::string>& languages() const noexcept { return tongues; }
    /** The number of a language, -1: not known. */
    [[nodiscard]] int language (std::string_view name) const noexcept;
    /** Where words begin: every group of pieces is one word. A word begins with a space; where a language has none, with every letter that is a word or a syllable by itself. */
    [[nodiscard]] std::vector<std::vector<int>> groups (std::span<const int> pieces) const;

private:
    std::vector<std::string> bytes; // of every piece
    std::unordered_map<std::string, int> known;
    std::unordered_map<std::uint32_t, int> rank; // of two pieces, one after the other
    std::vector<bool> banned;
    std::vector<std::string> tongues;
};

/** Whisper large v3 writes down what is said in a recording of any length: the words, when each of them is said and how sure it is of it. Three graphs (ML/zvista/scribe_graphs.py) with the weights of
    OpenAI's official file; the rules are those that OpenAI publishes with the network. The recording is cut where it is quiet into windows of at most half a minute. In each of them the
    likeliest piece of text is taken at every step, with the marks of time that the network puts around what it writes; without them it leaves out whole sentences after a pause. While it writes
    ten of its ears look at the place in the sound where the piece is said, and the way through these looks that never goes back tells when. ML/zvista/scribe.py. */
namespace scribe
{
    constexpr const char* kNets[] { "scribe_ear", "scribe_open", "scribe_hand" };
    constexpr const char* kTable = "scribe.words"; // beside them

    /** x: 16 kHz. language: "it", or empty: whatever it sounds like. */
    [[nodiscard]] bool write (LargeNets& nets, const std::vector<float>& x, const std::string& language, Script& out, const Progress& progress, std::string& error);
    /** Somebody has corrected the text. Words that are the same as before keep their times and how sure somebody was of them; those that are new are certain and are looked for in the sound.
        certain: he has read all of it, so all of it is. */
    [[nodiscard]] bool correct (LargeNets& nets, const std::vector<float>& x, const Script& before, std::string_view text, bool certain, Script& out, const Progress& progress, std::string& error);
    /** What the laboratory has heard in a vowel made of formulas: how likely each language is. worst: the largest difference. */
    [[nodiscard]] bool check (LargeNets& nets, std::span<const float> wanted, double& worst, std::string& error);

    // ---- steps of it, for the tests ----
    constexpr int kEnd = 50257, kMarks = 50365, kPieces = 51866; // the end of a text; the first mark of time (0.00 s); all pieces
    /** First and last sample of every window. */
    [[nodiscard]] std::vector<std::pair<std::size_t, std::size_t>> cuts (const std::vector<float>& x);
    /** Which pieces may come after what is written: the others are made impossible (minus infinity). next: the logarithm of how likely each is, without a common part. */
    void rules (std::vector<float>& next, std::span<const int> written, const Speller& speller);
    /** cost: rows (pieces) of `moments`. Every moment belongs to one piece, each piece has one at least, and none goes back: the first moment of every piece on the cheapest way. */
    [[nodiscard]] std::vector<int> cheapestWay (const std::vector<float>& cost, int pieces, int moments);
    /** It says the same thing again and again, or does not believe a word of it itself. */
    [[nodiscard]] bool lost (std::span<const int> pieces, double mean);
    /** How many pieces there are before it says for the second time what it has said before (four pieces in a row). */
    [[nodiscard]] std::size_t once (std::span<const int> pieces);
    /** Which words of `before` are still there: for every word of the new text the number of the old one, or -1. */
    [[nodiscard]] std::vector<int> sameWords (const std::vector<std::string>& before, const std::vector<std::string>& now);
} // namespace scribe

/** The text of a window, letter by letter, for the ear that is told what is said (ML/zvista/told.py). */
struct Letters
{
    static constexpr std::size_t kMost = 640;
    std::vector<float> code, when, last, sure; // kMost each: which letter (0: none), its time in the window, how long a letter lasts there (s), how sure somebody is of its word
};
/** words: those of the whole recording; from: the first sample of the window in x, 16 kHz; a window lasts half a minute. */
[[nodiscard]] Letters lettersOf (const Script& script, const std::vector<float>& x, std::size_t from);
} // namespace zygote::large
