#pragma once

#include "DSP/Core/Buffers.h"
#include "Large/NaturalLive.h"
#include "Large/Rvc/RvcLive.h"

#include <juce_core/juce_core.h>

#include <optional>

namespace zygote::voices
{
/** The natural engine on the live signal, or a voice of RVC in its place: opens the networks in the background, gives them to the thread of the host, and says how late they are, how hard they work and what is wrong. How
    late it will be is known from the moment that somebody asks for it, so that the host has to be told once and not again when it is ready. */
class LiveNatural final : private juce::Thread
{
public:
    LiveNatural();
    ~LiveNatural() override;

    /** Seconds that it may be late at the most: a voice of RVC in the longest chunks. */
    static constexpr double kLongest = 6.0;
    /** The next longer time that may be allowed for the work for a chunk; the longest stays. */
    [[nodiscard]] static double roomier (double allowance, bool rvc = false) noexcept;
    /** What is to be done, and with what. */
    struct Wish
    {
        juce::File voice;    // of the library. None: the performer's own, from the first ten seconds in which he is heard
        bool mends = false;  // the performer keeps his voice, and what is wrong with the recording goes
        bool ruined = false; // he is heard with the ear that has learnt to hear through damage
        large::NaturalMoments::Size size { 24, 12 };
        large::LargeNets::Setup nets;
        double allowance = 0.0; // seconds that the work for a chunk may take on this computer, as an earlier session has found out; 0: nobody knows. Not a part of what is asked for
        /** A voice of RVC or Applio says it all: of what is above only `nets` and `allowance` count. */
        struct Rvc
        {
            large::RvcVoice voice;
            large::PitchEar ear = large::PitchEar::Fcpe;
            large::RvcMoments::Size size; // chunk 0: the shortest that this computer holds
            std::int64_t stamp = 0;       // when its files were written: a voice that was added once more is another one
            int found = 0;                // which one that was in an earlier session. Not a part of what is asked for
            [[nodiscard]] bool operator== (const Rvc& o) const { return voice == o.voice && ear == o.ear && size == o.size && stamp == o.stamp; }
        };
        std::optional<Rvc> rvc;
        [[nodiscard]] bool operator== (const Wish& o) const;
    };
    /** The settings that it follows live. */
    [[nodiscard]] static bool uses (voice::Param p) noexcept;
    /** The same and those that count for files only (Large/Natural.h). All others belong to the light engine. */
    [[nodiscard]] static bool usesForFiles (voice::Param p) noexcept;
    struct State
    {
        enum What
        {
            Off,       // nobody has asked for it
            Listening, // to the performer, whose voice it needs
            Opening,
            Working,
            Failed
        } what = Off;
        double progress = 0.0; // of listening and opening
        juce::String problem;
        double load = 0.0;      // seconds of work for a second of sound
        juce::int64 missed = 0; // samples that came too late
        double allowance = 0.0; // what this computer needs, once it is known
        int chunk = 0;          // and hundredths of a second that a voice of RVC says at a time
        [[nodiscard]] bool tooSlow() const noexcept { return what == Working && load > 1.0; }
    };

    // ---- thread of the messages ----
    /** patient: the host renders without a clock. Then nothing can come too late, and the latency that was promised stays whatever this computer needs. */
    void prepare (double sampleRate, int maximumBlock, bool patient);
    /** Nothing: the other engine has the signal. Asked for the same again it goes on. */
    void want (std::optional<Wish> wish);
    [[nodiscard]] State getState() const;
    /** For a host that renders without a clock: until it works or cannot. False: it does not work. */
    bool waitUntilSettled (double seconds) const;
    /** The performer is another one: whatever is known of him is found out again. */
    void meetAgain();
    /** What is wished and what is found while it works. */
    large::NaturalMoments::Talk& getTalk() noexcept { return *talk; }
    large::RvcMoments::Talk& getRvcTalk() noexcept { return *rvcTalk; }
    /** Volume Envelope of the natural engine: 1 leaves the loudness of the voice, 0 takes that of the performer. */
    void setEnvelope (float keep) noexcept { envelope->store (keep, std::memory_order_relaxed); }

    // ---- thread of the host ----
    struct Levels
    {
        float input = 1.0f, output = 1.0f, mix = 1.0f; // gains, and the share of the new voice
        bool bypass = false, source = false, difference = false;
    };
    /** Somebody has asked for it. */
    [[nodiscard]] bool isWanted() const noexcept { return wantedNow.load (std::memory_order_relaxed); }
    /** ... and it has the signal. */
    [[nodiscard]] bool isWorking() const noexcept { return workingNow.load (std::memory_order_acquire); }
    /** The performer's pitch in what comes out now, Hz; 0: nobody sings or speaks. */
    [[nodiscard]] float pitchNow() const noexcept { return shownPitch.load (std::memory_order_relaxed); }
    /** Samples between what goes in and what comes out, as soon as somebody has asked for it. */
    [[nodiscard]] int latency() const noexcept { return late.load (std::memory_order_relaxed); }
    /** The performer goes through here all the time, whether it works or not: it may have to get to know him. */
    void listen (const float* mono, int n, bool patient) noexcept;
    /** Up to maximumBlock samples. patient: the host renders without a clock. */
    void process (float* const* io, int channels, int n, const Levels& levels, bool patient) noexcept;
    void reset() noexcept;

private:
    void run() override;
    juce::Result open (const Wish& wish);
    juce::Result openRvc (const Wish& wish, const std::function<bool()>& still, const std::function<large::Progress (double, double)>& going, std::unique_ptr<large::Moments>& out, double& allowance, int& chunk);
    [[nodiscard]] int latencyOf (const Wish& wish, int chunk, double allowance) const;
    [[nodiscard]] double inBlocks (double seconds) const;
    void say (State::What what, double progress, const juce::String& problem = {});

    std::shared_ptr<large::NaturalMoments::Talk> talk = std::make_shared<large::NaturalMoments::Talk>();
    std::shared_ptr<large::RvcMoments::Talk> rvcTalk = std::make_shared<large::RvcMoments::Talk>();
    std::shared_ptr<std::atomic<float>> envelope = std::make_shared<std::atomic<float>> (1.0f);
    mutable juce::CriticalSection guard; // of the wish and the state
    std::optional<Wish> wanted;
    int asked = 0; // counts the wishes
    State state;
    std::atomic<bool> wantedNow { false }, workingNow { false }, unhurried { false };
    std::atomic<int> late { 0 };
    std::atomic<float> shownPitch { 0.0f };

    mutable juce::SpinLock swap; // held for a moment by whoever exchanges the stream; the thread of the host only tries
    std::unique_ptr<large::LiveStream> stream;
    bool rvcSpeaks = false; // in the stream

    double fs = 48000.0;
    int block = 512; // of the host, the largest
    std::vector<float> mono, wet;
    std::array<voice::SampleDelay, 2> dry;
    float input = 1.0f, output = 1.0f, mix = 1.0f, through = 0.0f; // where the smoothed levels are

    // The performer's own voice, gathered by the thread of the host.
    static constexpr double kGather = 10.0;
    std::vector<float> gathered;
    std::atomic<int> count { 0 };
    std::atomic<bool> gathering { false };
};
} // namespace zygote::voices
