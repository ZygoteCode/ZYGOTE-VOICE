#pragma once

#include "Large/LargeNets.h"

#include <limits>

namespace zygote::large
{
/** What a recording says, how high, and how it looks. */
struct Heard
{
    static constexpr std::size_t kWords = 768;
    std::vector<float> slow;  // the sound at 16 kHz
    std::vector<float> words; // kWords numbers every 20 ms (Whisper)
    std::vector<float> hz;    // every 10 ms, 0 without a pitch (RMVPE)
    std::vector<float> sure;  // how certain it is
    MelRows look;             // a row for every 512 samples at 44.1 kHz
    std::vector<float> seen;  // kMouth numbers for every one of these rows: how he moves his mouth, without his voice
};
/** ruined, script: see LargeNets::words(). */
[[nodiscard]] bool hear (LargeNets& nets, const std::vector<float>& x44, Heard& out, const Progress& progress, std::string& error, bool ruined = false, const Script* script = nullptr);

/** How bright somebody is on the mean: the spectrum of the loud moments in steps of the mel scale between 90 Hz and 17 kHz, dB. */
constexpr int kColours = 28;
using Colours = std::array<double, (std::size_t) kColours>;
[[nodiscard]] Colours coloursOf (const std::vector<float>& x44);

/** A voice that is copied from recordings alone, ready for any performance. */
struct NaturalVoice
{
    static constexpr double kLongest = 180.0; // seconds of recordings that are listened to
    Heard heard;
    std::array<float, 192> who {}; // CAMPPlus, the mean over all of it
    Colours colours {};
    std::array<float, 1> room { -70.0f }; // roomOf: how loud its pauses are
    [[nodiscard]] static bool make (LargeNets& nets, std::vector<float> x44, NaturalVoice& out, const Progress& progress, std::string& error, bool ruined = false, const Script* script = nullptr);
    /** What was heard, kept on the disk, so that a voice is listened to only once; about 10 MB a minute. key: what it was heard with and what was heard. With another key, or when a
        single byte has changed, load() says no. */
    [[nodiscard]] bool store (const std::filesystem::path& file, std::string_view key) const;
    [[nodiscard]] static bool load (const std::filesystem::path& file, std::string_view key, NaturalVoice& out);
    /** The key for these recordings and the networks that would listen to them. */
    [[nodiscard]] static std::string keyFor (const LargeNets& nets, const std::vector<float>& x44);
};

struct NaturalSettings
{
    enum class Key
    {
        Auto,  // a song keeps its key, as far as the voice gets there; speech goes to the usual pitch of the voice
        Song,
        Speech,
        Kept // as performed
    };
    Key key = Key::Auto;
    double semitones = 0.0;  // on top of that
    double likeness = 1.0;   // how much further than the network says where the example makes the difference; only where the performer has a pitch
    double most = 0.3;       // so much of it at the most: the likeness hardly gains by more, and the sound suffers
    double height = 1.0;     // speech goes to the usual pitch of the voice, but so much of the height to which his mood carries the performer stays
    double spare = 0.5;      // in songs, on his consonants instead so much of the way back to what anybody would say
    bool strict = true;      // in songs no pitch where it is not certain: breaths are not sung. In speech it takes weak voice away, the ends of words and what a b has in its closure
    double push = 0.7;       // the same where everything that it is told makes the difference
    double sung = 1.0;       // the same in songs: with 1 instead of 0.7 every judge of singing hears more (SingMOS 4.15 to 4.22), and no word or likeness is lost
    double until = 1.0;      // from this moment of the way on nothing is pushed any more: one question instead of two
    double dynamics = 1.0;   // share of the performer's accents and crescendi that comes back
    double breath = 0.0;     // share of the performer's breath that comes back above 1.5 kHz (breathe): the network makes held notes as regular as a machine
    double tone = 0.8;       // share of the way from the mean colour that comes out to that of the recordings
    int late = 7;            // steps for the detail, after five small ones in which it is settled who says what
    bool himself = false;    // the voice is the performance itself, a bad recording that is to be mended: no phrase is shown its own passage, and the twin works that has learnt this, if it is there
    double glide = 0.0;      // rows of 12 ms over which the way to the voice comes and goes; from one moment to the next it tears the sound
    double window = 1.0;     // how clearly the network sees the performer's mouth, if it has a window
    double shut = 0.33;      // from this moment of the way on the window is shut: what is said is settled by then, and who says it must not be seen from him. 1: never, for mending
    double keep = 0.0;       // the way begins so far along, at the spectrogram of the performance: what it says stays, and what is wrong with it too. For mending
    double trust = 0.0;      // dB: a place of a ruined recording that is likely to be so far from the good one is half believed, one that is nearer stays (healthOf). For mending
    double after = 0.0;      // ms that the pitch is asked later than the middle of a frame: 5 for the published weights
    unsigned seed = 0;
    int attempts = 1;        // so many, each from a chance of its own; of every phrase the one is kept in which Whisper hears best what the performer says. The plug-in makes one: three are no better any more (docs/validation/results.md, 46)
    const Script* script = nullptr; // what is said in a recording that is mended, if somebody has written it down
    const std::vector<float>* noise = nullptr; // tests: 128 numbers for every frame in place of our own
};

/** A performance at 44.1 kHz in the wanted voice, as long and as loud as it was. Seed-VC (Liu 2024) with its network for singing: a walk from noise to the spectrogram that is told
    what is said, how high, who speaks, and shown up to 20 seconds of him, the ones that this phrase needs; BigVGAN makes the sound. ML/zvista/seedvc.py is the
    same in the laboratory. */
[[nodiscard]] bool convertNaturally (LargeNets& nets, const NaturalVoice& voice, const std::vector<float>& performance, const NaturalSettings& settings, std::vector<float>& out, const Progress& progress, std::string& error);

// ---- the parts of it that are plain arithmetic, for tests ----

/** Share of the time with a pitch in which its course under any vibrato rests within 80 cents for a fifth of a second. People who speak: 0.41 at the most; who
    sing: 0.51 at the least. */
[[nodiscard]] double held (const std::vector<float>& hz);
/** The pitch where it is certain, and from there on as long as it is neither lost nor jumps. The lowest threshold hears one in breaths and consonants too. */
[[nodiscard]] std::vector<float> sungOf (const std::vector<float>& hz, const std::vector<float>& sure);
/** Every value becomes the mean of its neighbourhood, weighed by a bell so many values wide; the ends go on as they are. */
[[nodiscard]] std::vector<float> glided (const std::vector<float>& x, double width);
/** The pitch goes on through the closure of a b, d or g, where the voice is so weak that no pitch is certain: without one the network makes a p, t or k of it, and Italian sounds foreign. A
    gap of at most 0.16 s is closed where there is voice in it: from 70 to 400 Hz at most 32 dB under the loud moments, and 9 dB more than from 1 to 8 kHz. slow: the sound at 16 kHz. */
[[nodiscard]] std::vector<float> bridgedOf (std::vector<float> hz, const std::vector<float>& slow);
/** 0 to 1 for every row of 512 samples at 44.1 kHz: where somebody hisses, bursts or breathes. */
[[nodiscard]] std::vector<float> consonantsOf (const std::vector<float>& x44, int rows);
/** Phrases of at most `room` rows, first and end, that lap over by 16 rows, cut where it is calmest. calm: loudness every 20 ms, dB. None is a short rest at the end: the network has never
    learnt from less than four seconds. Silences of two seconds and more belong to no phrase: between two verses there is nothing to work out. */
[[nodiscard]] std::vector<std::pair<int, int>> phrasesOf (const std::vector<float>& calm, int rows, int room);
/** For every phrase (rows) the attempt that says best what the performer says. words: 768 numbers every 20 ms; slow: the performer at 16 kHz, whose pauses do not count. */
[[nodiscard]] std::vector<int> closestOf (const std::vector<float>& words, const std::vector<std::vector<float>>& made, const std::vector<float>& slow, const std::vector<std::pair<int, int>>& phrases);
/** One sound out of several of the same length, phrase by phrase; where the phrases lap over one passes into the other. */
[[nodiscard]] std::vector<float> joined (const std::vector<std::vector<float>>& sounds, const std::vector<std::pair<int, int>>& phrases, const std::vector<int>& chosen);
/** Makes a finished voice as breathy as the performer is, moment by moment, above 1.5 and above 3.5 kHz. A voice is so much like itself one period later, p for him and q for y; when the share a
    of y is exchanged for noise of the same spectrum and the same course, what is left is (1 - a) q; so a = 1 - p / q, never more than 0.6 and nothing where y is breathy enough. No
    louder, no softer, and nothing changes below. Both at 44.1 kHz. */
void breathe (const std::vector<float>& performer, std::vector<float>& y, double share, unsigned seed = 0);
/** No burst of the conversion louder than the performer's own: the network makes a real click, that rings, of every small noise of a mouth. In four regions (up to 150 Hz, to 1, to 4 kHz, above) a
    moment of 4 ms that sticks out of the 40 ms before and after it by more than 6 dB may be as loud as the performer's loudest within 20 ms and 3 dB more, both held against their loud
    moments, or 6 dB above what surrounds it, whichever is more. Both at 44.1 kHz. needed: only so many samples at the end are wanted, the others are listened to and left alone (the live engine). */
void clicks (const std::vector<float>& performer, std::vector<float>& y, std::size_t needed = std::numeric_limits<std::size_t>::max());
/** How loud the pauses of a recording are, dB under its loud moments: the room, the microphone. -70 to -30. */
[[nodiscard]] double roomOf (const std::vector<float>& x, double rate);
/** In the pauses of the performer the conversion makes no sounds that nobody made. The room of the voice stays (roomOf), because a voice that stands in nothing at all sounds cut off, and what
    dies away may do so, 60 dB in 0.35 s. Both at 44.1 kHz. */
void hush (const std::vector<float>& performer, std::vector<float>& y, double room = -70.0);
/** What of a ruined recording stays. */
struct Health
{
    std::vector<float> stays;         // rows of 128 bands: the share of the old sound there, 0 to 1
    std::array<float, 128> colour {}; // dB that the microphone of the recording has added to every band, as far as that is sure
};
/** ruined, mended: rows of 128 bands; away: how many dB every point of the ruined one is likely to be from the good one (illnessOf). So much of the old sound stays: 1 / (1 + (away / dB)^4),
    with 2.8 times as many dB where he hisses or bursts (hiss, a number from 0 to 1 for every row, consonantsOf): there a lost sound costs a word, and noise is not heard.
    A recording that was good stays what it was; before, all of it was made anew, and that took it 7 dB away. The colour is the mean of the difference where both go together. ML/zvista/doctor.py. */
[[nodiscard]] Health healthOf (const std::vector<float>& ruined, const std::vector<float>& mended, const std::vector<float>& away, double dB, const std::vector<float>& hiss = {});
/** Where the recording is healthy its own wave stays, not a copy that a vocoder has made; where it is ruined the new one sounds. Both at 44.1 kHz, put together in the short-time spectrum. */
void splice (const std::vector<float>& ruined, std::vector<float>& made, const Health& health);
/** What the network "doctor" says of the spectrogram of a recording (after evenOut): how many dB each of its points is likely to be from the good recording. ML/zvista/doctor.py. */
bool illnessOf (LargeNets& nets, const MelRows& look, std::vector<float>& away, std::string& error);
/** The 192 numbers that say who somebody is, told from a ruined recording -> what they would be from a good one (ML/tools/heal_print.py): 0.58 to 0.71 alike with another good one of him. */
[[nodiscard]] std::array<float, 192> healedOf (const std::array<float, 192>& who);
/** Octaves that somebody speaks above his usual pitch, which the 192 numbers that say who he is tell within 2.5 semitones: a rise of r semitones counts r r / (r + 1), and nothing
    downwards. Joy +5, surprise and fear +4, anger +2 semitones; calm speech half a one. ML/zvista/height.py */
[[nodiscard]] double aboveUsual (const std::array<float, 192>& who, const std::vector<float>& hz);
/** Octaves that a song has to move for a voice: none if the voice gets there. */
[[nodiscard]] int octavesFor (const std::vector<float>& performer, const std::vector<float>& voice);
/** The same in two parts, for somebody who asks again and again. How far a voice reaches, log2 of hertz; and the octaves for it: another number than `now` only if it is clearly better. */
struct Reach
{
    double low = 0.0, high = 0.0;
};
[[nodiscard]] Reach reachOf (const std::vector<float>& voice);
[[nodiscard]] int octavesFor (const std::vector<float>& performer, const Reach& voice, const int* now = nullptr, std::size_t enough = 20);
/** Pieces of the reference (first and end, in steps of 20 ms) that bring the most moments of the performance near a sound of the voice; at most `seconds`. from, to: only this part
    of the performance; himself: see NaturalSettings. */
[[nodiscard]] std::vector<std::pair<int, int>> exampleFor (const Heard& performance, const Heard& voice, double octaves, double seconds, bool himself = false, int from = 0, int to = -1);
/** Without rumble (below 45 Hz, filtered there and back, so that nothing moves in time) and with its loud moments at -20 dBFS, as in the lessons of the networks. Says how loud they were before;
    what is all but silent stays as it is. 44.1 kHz. */
double evenOut (std::vector<float>& x44);
/** The mean spectrum of y brought to that of the voice: `share` of the way, never more than 6 dB, the loudness as before. Of a song only above 1 kHz, because below the mean
    tells which notes were sung. */
void tone (std::vector<float>& y, const Colours& voice, double share, bool sings);
/** The slow course of the performer's loudness on the conversion, over so many seconds: 0.08 for the accents of speech, 0.025 for songs, where a vibrato is a pulse of loudness too. Both at 44.1 kHz.
    whole: not only its course, but how loud he is on the mean too. */
void swell (const std::vector<float>& performer, std::vector<float>& y, double share, double seconds = 0.08, bool whole = false);
/** Place of a pitch among the 254 steps of the network's table, between two of them; 1: nobody sings. hz: every 10 ms; it is asked `after` ms later than the middle of the row of 11.6 ms. */
[[nodiscard]] float noteAt (const std::vector<float>& hz, double row, double after, double octaves);
/** These pieces of what was heard (first and end, in steps of 20 ms) one after the other, at most so many rows of the spectrogram. */
[[nodiscard]] Heard cutOut (const Heard& all, const std::vector<std::pair<int, int>>& pieces, int rows);
} // namespace zygote::large
