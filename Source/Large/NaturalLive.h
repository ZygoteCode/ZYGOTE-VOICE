#pragma once

#include "DSP/Engine/SourceProfile.h"
#include "Large/LiveStream.h"
#include "Large/Natural.h"

#include <future>
#include <random>
#include <span>

namespace zygote::large
{
/** The mean colour of what comes out goes to that of the voice's recordings, as tone() does for files, but on the spectrogram and before it is sung: that costs nothing and comes no later. It knows only what has been
    said so far, and believes it as far as it is enough. ML/zvista/live.py, Tone. */
class LiveTone
{
public:
    static constexpr std::size_t kBands = 128;
    /** look: rows of the voice's recordings, natural logarithms. share: of the way; 0: nothing happens. */
    void prepare (const std::vector<float>& look, double share);
    void reset();
    /** Rows as the network has made them. */
    void hear (const float* rows, int count);
    /** For every band, to be added to the logarithms. sings: only above 1 kHz, because below the mean tells which notes were sung. */
    [[nodiscard]] std::array<float, kBands> gain (bool sings) const;

private:
    double part = 0.0, seen = 0.0;
    std::array<double, kBands> voice {}, sum {};
    std::vector<float> last; // how loud the last rows were
};

/** The natural engine a moment at a time (docs/architecture/live_engine.md): a chunk of a performance and a little of what comes after it go in, the chunk in another voice comes out. The networks are those of
    the engine for files, taught to work like this: what is finished they are told once and remember, and only the new rows are worked out. ML/zvista/live.py, Stream. */
class NaturalMoments final : public Moments
{
public:
    /** Rows of 11.6 ms: what comes out at once, and what is heard ahead of it. */
    struct Size
    {
        int chunk, ahead;
    };
    static constexpr std::array<Size, 2> kSizes { { { 12, 8 }, { 24, 12 } } }; // a multiple of twelve, see kRows
    static constexpr int kShown = 775, kPast = 172; // rows of the voice that the network is shown, and of the past that it remembers

    using Key = NaturalSettings::Key;
    /** What is wished and what is found while it works, from and for any thread. */
    struct Talk
    {
        std::atomic<Key> key { Key::Auto };
        std::atomic<float> semitones { 0.0f };  // on top of that
        std::atomic<float> expression { 1.0f }; // share of his accents and crescendi that comes back
        /** Who performs: his pitches in Hz, every twentieth of the way from the lowest to the highest, and whether he sings. An earlier session knows it, or the engine finds it out in the first eight seconds of voice and
            leaves it here, so that a song sounds the same every time. The first one 0: nobody knows yet, or it is to be found out again. */
        std::array<std::atomic<float>, 21> his {};
        std::atomic<bool> sings { false };
        std::atomic<float> moved { 0.0f }; // semitones from him to the voice, as they are now
        std::array<std::atomic<float>, 512> course {}; // his pitch in Hz for every row of the last seconds, by its number modulo 512
    };

    /** The networks of this kind of work are installed. mends: the voice stays the performer's own, and what is wrong with the recording goes. */
    [[nodiscard]] static bool isThere (const LargeNets& nets, bool mends);
    /** Opens the networks and tells them who the voice is; takes seconds. ruined: the performer is heard with the ear that has learnt to hear through damage. Null with a message. */
    [[nodiscard]] static std::unique_ptr<NaturalMoments> open (const LargeNets::Setup& setup, const NaturalVoice& voice, Size size, bool mends, bool ruined, std::shared_ptr<Talk> talk, const Progress& progress, std::string& error);

    /** The whole engine on a voice made of nothing but formulas: 128 bands for every row of what comes out. What the laboratory got lies beside the network ("live.check"), first for another voice, then for a mended one. */
    static bool prove (const LargeNets::Setup& setup, bool mends, std::vector<float>& rows, std::string& error);
    /** How far two of them are apart, dB, where there is sound. */
    [[nodiscard]] static double apart (std::span<const float> a, std::span<const float> b);

    [[nodiscard]] double rate() const override { return 44100.0; }
    [[nodiscard]] int step() const override { return size.chunk * kHop; }
    [[nodiscard]] int reach() const override { return size.ahead * kHop; }
    bool next (const float* heard, float* said, std::string& error) override;
    /** The chunk is finished: the network is told so, and remembers it. */
    bool settle (std::string& error) override;
    void reset() override;
    /** For comparisons with the laboratory: the noise from which the rows to come begin, 128 numbers for each, in place of our own. After reset(). */
    void beginFrom (std::vector<float> rows) { noise = std::move (rows); }
    /** For measurements: seconds that the parts of the work have taken since reset(). */
    struct Spent
    {
        double words = 0.0, notes = 0.0, guide = 0.0, seen = 0.0, walk = 0.0, sound = 0.0, after = 0.0, settle = 0.0;
        int chunks = 0;
    };
    [[nodiscard]] const Spent& spent() const noexcept { return took; }

private:
    static constexpr int kHop = 512, kBands = 128, kLayers = 17;
    static constexpr int kReads = 258, kSees = 860, kSings = 14, kSung = 8; // rows that the guide reads; that tell the window what is usual; of the past and of the future that the vocoder is given
    /** Frames of 10 ms: that RMVPE hears at once, 0.95 s, which is as good as more; at the beginning of them, where it knows too little of what was; that are remembered, for the guide reads three seconds. */
    static constexpr int kNote = 96, kNoteEdge = 16, kNotes = 320;

    NaturalMoments (const LargeNets::Setup& s, Size z, bool m, std::shared_ptr<Talk> t) : nets (s), size (z), mends (m), talk (std::move (t)) {}
    /** What the guide says and what is seen about the last chunk + ahead rows before `end`. */
    bool listen (std::int64_t end, std::vector<float>& told, std::vector<float>& seen, std::string& error);
    /** What the window shows of the last chunk + ahead rows before `end`. even: see evening(). */
    [[nodiscard]] std::vector<float> see (std::int64_t end, float even) const;
    /** What is said in the rows that the guide reads, up to `end`: by the ear that hears a moment at a time and remembers, or, where it is not installed, by the one for files, which hears the last half minute anew every
        time and knows nothing of what comes. */
    bool hearQuickly (std::int64_t end, std::vector<float>& said, std::string& error);
    bool hearAnew (std::int64_t end, std::vector<float>& said, std::string& error);
    bool openEar (bool ruined, std::string& error);
    bool openVocoder (std::string& error);
    bool readGuide (const std::vector<float>& words, const std::vector<float>& notes, std::vector<float>& told, std::string& error);
    /** How far it is from him to the voice, in octaves, after some rows more of his pitch: speech goes to the usual pitch of the voice, a song by whole octaves, and as long as it is not certain what it is, the key is kept. */
    struct Shift
    {
        double before = 0.0, now = 0.0; // octaves
        std::int64_t turn = 0;          // the first row with the new one
    };
    /** pause: the first row of the chunk at hand that comes after a moment without a voice, or -1. The first key is chosen as soon as he makes a sound, for any guess is better than his own height in another voice; from
        then on it changes where he is silent for a moment, and nobody hears it. start: the first row of the chunk. */
    Shift toVoice (const std::vector<float>& rows, std::int64_t start, std::int64_t pause);
    /** What brings his loud moments of the last seconds to -20 dBFS: the networks have learnt from such recordings. */
    [[nodiscard]] double evening() const;
    /** The performer's loudness and his silences on what has just been made. */
    void after (float* said);
    /** The card is told what has been said, on a thread of its own while the processor looks after the sound; settle() waits for it. */
    bool tell (std::string& error);

    LargeNets nets;
    Size size;
    bool mends;
    std::shared_ptr<Talk> talk;
    std::unique_ptr<Network> ear, quick, pitch, guide, walker, vocoder; // one of the two ears
    Memory voice, memory; // of the voice alone; and with the past
    std::vector<Array> finished; // what the network still has to be told of the last chunk
    int filled = 0;       // rows of the past that are remembered
    std::vector<float> who;
    double room = -70.0;
    Reach reach_;               // of the voice
    double usual = 0.0;         // its usual pitch, log2 of hertz
    std::vector<float> his;     // the pitches of the performer that are known
    bool settled = false;       // they are enough
    bool rehearsing = false;    // it says something for itself: nobody performs
    LiveTone tone, rehearsed;   // as it is now; as it was after the rehearsal: every performance begins there, so that a song sounds the same every time
    int octaves = 0;            // of a song
    bool chosen = false;        // a first key
    double moved = 0.0;
    std::int64_t followed = 0;  // rows of his pitch that have been looked at
    voice::MaterialObserver material;

    /** Takes out what is below 45 Hz, once and forwards: the engine for files does it there and back. */
    struct Rumble
    {
        double a = 0.0, b = 0.0, c1 = 0.0, c2 = 0.0, d1 = 0.0, d2 = 0.0;
        [[nodiscard]] float next (float x) noexcept;
    } rumble;
    std::vector<float> clean;           // what is new, without it
    std::vector<float> noteHz, noteSure;      // what RMVPE has said; about the last frames, which had no future, it is asked again
    std::int64_t notesFirst = 0;              // number of the first of them
    // The quick ear. Twelve rows of the spectrogram have seven of its values, 139.3 and 140 ms: it is given the sound a two-hundredth slower than it was, so that the two go together for ever.
    static constexpr int kRows = 12, kValues = 7, kPlaces = 1500, kAgo = 500; // places that Whisper knows, which come round again; values of the past that it remembers
    Memory nothingYet, earlier;
    int earlierFilled = 0;
    Resampler toEar;
    std::vector<float> earSound, known;       // the last of its sound; what it has said of the last chunks
    std::int64_t earSoundAt = 0, knownAt = 0; // the first sample and the first value in there
    std::vector<std::pair<std::int64_t, float>> loudest; // of every chunk of the last half minute
    Resampler slower;
    WordsAgain heardWords;
    std::vector<float> sound, slow;     // the last half minute at 44.1 and at 16 kHz
    std::int64_t soundAt = 0, slowAt = 0; // numbers of their first samples
    std::int64_t row = 0;               // the first one that comes out next
    Spent took;
    std::vector<float> noise, look, tail, made; // of the rows ahead; the last finished rows; what two chunks have in common; the last seconds before after()
    std::mt19937 dice;
    std::normal_distribution<float> normal;
    std::string untold;        // why it could not be told
    std::future<bool> telling; // tell(); the last member, so that it has come to its end before the networks go
};
} // namespace zygote::large
