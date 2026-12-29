#pragma once

#include "DSP/Engine/PerformanceMap.h"
#include "DSP/Engine/Restorer.h"
#include "DSP/Engine/SourceProfile.h"
#include "DSP/Identity/VoiceModel.h"
#include "DSP/Neural/ListenerNet.h"
#include "DSP/Pitch/PitchDetection/PitchAnalyzer.h"

#include <array>
#include <memory>
#include <vector>

namespace zygote::voice
{
/** The networks and the patience of one quality. */
struct QualitySetup
{
    std::shared_ptr<const ListenerNet> listener;
    std::shared_ptr<const CoreNet> core;
    std::shared_ptr<const MenderNet> mender; // null: a restoration only enhances
    int pitchLookahead = 0;         // decisions of the tracker, 2.5 ms each
    double lowestHz = 70.0, highestHz = 1100.0;
    double slopeReach = 0.03;       // seconds on both sides that the slope of the pitch may look at
    bool quick = false;             // waits for no more than a steady pitch needs, and uses noise windows of half the length
    [[nodiscard]] bool ready() const noexcept { return listener != nullptr && core != nullptr; }
};

/** Pitch decisions of the last second. */
class RecentPitch
{
public:
    void reset() noexcept { total = 0; }
    void add (double seconds, double f0, bool voiced, double voicing) noexcept;
    [[nodiscard]] PitchCurve::Point at (double seconds, double reach) const noexcept;

private:
    static constexpr int kSize = 512;
    struct Decision
    {
        double seconds = 0.0, logF0 = 0.0, voicing = 0.0;
        bool voiced = false;
    };
    [[nodiscard]] const Decision& get (std::int64_t i) const noexcept { return data[(std::size_t) (i & (kSize - 1))]; }
    [[nodiscard]] double logPitch (std::int64_t from, double seconds) const noexcept;
    std::array<Decision, (std::size_t) kSize> data {};
    std::int64_t total = 0;
};

/** One or two voices mixed into one: straight lines between their operators, and both memories by their share. */
struct VoiceMix
{
    void prepare (const CoreNet& core);
    /** Works out the mix again when something has changed. b may be null. */
    void set (const VoiceModel* a, const VoiceModel* b, double blend) noexcept;
    [[nodiscard]] bool valid() const noexcept { return mixed.core != nullptr && filled; }
    /** Both only right after set(): the memories stay with the voices, which may be gone later.
        What is said, as the mix says it (VoiceMemory::lean). */
    void lean (const std::array<float, (std::size_t) kContent>& content, bool voiced, float share, std::array<float, (std::size_t) kContent>& out) const noexcept;
    /** The answer of the mix (VoiceModel::answer). */
    void answer (const float* features, const float* content, double sounding, Movement& movement, std::array<float, (std::size_t) kEnvelope>& out) const noexcept;
    VoiceModel mixed;

private:
    const VoiceModel *first = nullptr, *other = nullptr;
    std::uint64_t lastA = 0, lastB = 0; // serial numbers: addresses may be used again
    double lastBlend = -1.0;
    bool filled = false;
};

/** What another, slower pitch tracker says, every 10 ms from time 0 on: Hz (0: nobody sings) and how sure it is, 0 to 1. */
struct PitchHint
{
    float hz = 0.0f, sure = 0.0f;
};
/** Our own pitch in the light of a hint: the hint decides which octave is meant, and whether there is a pitch at all where it is certain. The
    cents stay ours: they are finer. */
[[nodiscard]] PitchCurve::Point guided (PitchCurve::Point own, double seconds, const std::vector<PitchHint>& hints) noexcept;

/** Everything between a mono voice and its converted copies, frame by frame, for one quality. With restoration the envelopes that the voice had come
    first (MenderNet, Restorer), and everything after them hears those: words, performance, conversion. The synthesis still starts from the recording.

    The work of a frame is cut into pieces that are done while the samples of the next half frame arrive, always at the same sample
    positions: no thread, no burst, and the result does not depend on the block size of the host. After prepare() nothing allocates. */
class Pipeline
{
public:
    static constexpr int kLanes = 2;

    void prepare (double sampleRate, const QualitySetup& setup, bool restoring = false);
    /** Silence, as at the start. What was learnt about the source stays: hosts reset at every start of the transport. */
    void reset() noexcept;
    void forgetSource() noexcept;
    /** Takes over what another quality has learnt about the source. */
    void learnFrom (const Pipeline& other) noexcept;
    [[nodiscard]] int latency() const noexcept { return delay; }
    [[nodiscard]] bool ready() const noexcept { return setup.ready(); }

    struct Lane
    {
        const VoiceModel *voice = nullptr, *second = nullptr;
        double blend = 0.0;
        double extra = 0.0; // semitones on top of the settings
        bool on = false;
    };
    struct Settings
    {
        std::array<Lane, (std::size_t) kLanes> lane;
        ParamSet parameters;
        const KnownSource* profile = nullptr; // saved with the session; null: learnt while listening
        // Files only, where time does not matter: a second opinion on the pitch, and a place for the targets of every frame.
        const std::vector<PitchHint>* hints = nullptr;
        std::array<std::vector<TargetFrame>, (std::size_t) kLanes>* keep = nullptr;
        std::array<std::vector<std::array<float, (std::size_t) kSurface>>, (std::size_t) kLanes>* surfaces = nullptr; // and for what lies beyond the envelopes
    };
    /** Read at every frame; the caller keeps the voices alive. */
    Settings settings;

    /** partials[l], rest[l]: the two halves of the converted voice of every lane, latency() samples late. */
    void process (const float* voice, float* const* partials, float* const* rest, int n) noexcept;

    struct State // of the newest finished frame, for displays
    {
        double sourceF0 = 0.0, targetF0 = 0.0;
        float loudness = -120.0f, confidence = 0.0f;
        float identity = 0.0f; // how much of the way from the source to the voice has been made, over the last seconds
        float drift = 0.0f;    // dB between what sounds and what the voice would answer, over the last seconds
        bool singing = false;      // what is at work: the key is kept
        bool heardSinging = false, heardSpeech = false; // what was heard, whatever the settings say; neither: in doubt
        double heldShare = 0.0, learnt = 0.0; // seconds of voice the profile rests on
        VoiceNormal normal;
        Envelope source, target;
        std::array<float, (std::size_t) kEnvelope> correction {}; // dB that the restoration moves every band by, over the last seconds
        double edge = 0.0;                                        // the recording has nothing above this, Hz
        HeardColour colour;
        std::int64_t frame = -1;
    };
    [[nodiscard]] const State& state() const noexcept { return shown; }
    /** The lane has been converting for long enough to be heard. */
    [[nodiscard]] bool laneReady (int lane) const noexcept { return lanes[(std::size_t) lane].running > 5 || ! setup.ready(); }

private:
    struct Slot
    {
        std::int64_t frame = -1, centre = 0;
        PitchCurve::Point pitch;
        Envelope envelope, mended;                // of the recording; of the voice, as far as anybody knows
        std::array<float, (std::size_t) kBands> plain {};
        std::array<float, (std::size_t) kEnvelope> doubt {}; // ln of the variance of `mended`, dB squared
        float recorded = -120.0f, loudness = -120.0f; // of the two
        FrameStyle style;
        PartialFrame partials;
        PhasePath path;
        std::array<float, (std::size_t) kContent> content {};
        std::array<std::array<float, (std::size_t) kContent>, (std::size_t) kLanes> said {}; // the content as the voice of the lane says it
        std::array<double, (std::size_t) kLanes> sounding {}, octaves {}; // log2 Hz; octaves the lane is moved by
        std::array<NoiseShaper::Gains, (std::size_t) kLanes> gains {}, fresh {};
        std::array<bool, (std::size_t) kLanes> lost {}; // the recording has nothing where the voice asks for breath
        std::array<std::vector<float>, (std::size_t) kLanes> features; // of the core, until it is their turn
        std::array<bool, (std::size_t) kLanes> answered {};
    };
    static constexpr int kSlots = 128;
    [[nodiscard]] Slot& slot (std::int64_t f) noexcept { return slots[(std::size_t) (f & (kSlots - 1))]; }

    /** A ring; a readable one can be read as one piece up to its length, because everything is written twice. */
    struct Ring
    {
        std::vector<float> data;
        int size = 0;
        void prepare (int least, bool readable);
        void clear() noexcept { std::fill (data.begin(), data.end(), 0.0f); }
        void write (std::int64_t at, const float* x, int n) noexcept;
        [[nodiscard]] const float* read (std::int64_t at) const noexcept { return data.data() + (at & (size - 1)); }
        void add (std::int64_t at, const float* x, int n) noexcept;
        void take (std::int64_t at, float* out, int n) noexcept;    // and clears
    };

    [[nodiscard]] bool singing() const noexcept;
    [[nodiscard]] bool samePerson() const noexcept;
    [[nodiscard]] const KnownSource* known() const noexcept;
    void startFrame() noexcept;
    [[nodiscard]] double costOf (int piece) const noexcept;
    void piece (int p) noexcept;
    void analyse() noexcept;
    void takeApart() noexcept;
    void understand() noexcept;
    void ask (int lane) noexcept;
    void answer (int lane) noexcept;
    void render (int lane) noexcept;
    [[nodiscard]] double pitchFor (int lane, std::int64_t f) noexcept;

    QualitySetup setup;
    double fs = 48000.0;
    int delay = 0, ahead = 0, soon = 0, patience = 0, pieces = 0, pieceDone = 0; // soon: look-ahead of the networks, at most `ahead`
    bool restoring = false;
    int behind = 0; // look-ahead of the mender: by so many frames everything after it is later
    bool listening = false; // the Listener has been given a frame
    std::int64_t now = 0, frame = 0, due = 0;
    std::vector<std::int64_t> schedule; // sample position at which every piece of the frame at work is done
    bool working = false;

    std::unique_ptr<tune::PitchAnalyzer> analyzer;
    RecentPitch pitch;
    RepAnalyzer rep;
    Decomposer decomposer;
    SourceProfile profile;
    MaterialObserver material;
    std::vector<Slot> slots;
    Ring input, restRing, breathRing;
    Breath breath;
    std::vector<float> scratch, half;
    FrameStream listener;
    std::array<float, (std::size_t) ListenerNet::kInput> heard {};
    std::array<float, (std::size_t) kContent> contentNow {};
    FrameStream mender;
    DamagePicture picture;
    Restorer restorer;
    std::array<float, (std::size_t) MenderNet::kInput> looked {};
    std::array<float, (std::size_t) MenderNet::kOutput> advice {};

    struct LaneState
    {
        VoiceMix mix;
        CoreStream core;
        PerformanceReader reader;
        EnvelopeMap map;
        DirectSynth synth;
        std::array<float, (std::size_t) kEnvelope> reply {};
        Movement movement;
        TargetFrame target;
        Ring partials, rest;
        std::int64_t rendered = 0; // middle of the last window of the rest
        double octaves = 0.0;
        int waited = 0;  // frames that a better transposition has been waiting for a pause
        int running = 0; // frames converted since the lane was switched on
        bool on = false, asked = false, moved = false, begun = false;
    };
    std::array<LaneState, (std::size_t) kLanes> lanes;
    MapSettings weights;
    VoiceNormal normal;
    State shown;
    int menderPieces = 0, listenerPieces = 0, corePieces = 0;
};
} // namespace zygote::voice
