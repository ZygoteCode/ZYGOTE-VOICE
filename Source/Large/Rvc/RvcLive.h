#pragma once

#include "Large/LiveStream.h"
#include "Large/Rvc/Rvc.h"
#include "Large/Rvc/Vad.h"

#include <atomic>

namespace zygote::large
{
/** A voice of RVC or Applio while somebody speaks or sings (docs/architecture/rvc.md). The networks and all settings are those of Applio's live engine. What is done otherwise, because it sounds nearer to the whole file or comes
    earlier: the sine under the voice and all noise go on from chunk to chunk instead of beginning again, so that two chunks fit together without being searched for a place to fit; the generator is told a little of what it has
    just said; what nobody has said yet is the mirror of what was said, not silence, and a long pause does not make the ear forget. */
class RvcMoments final : public Moments
{
public:
    /** Hundredths of a second. */
    struct Size
    {
        int chunk = 5;   // that come out at once
        int ahead = 5;   // that are heard after these; Applio's Crossfade Overlap Size
        int before = 250; // that are heard before; its Extra Conversion Size
        [[nodiscard]] bool operator== (const Size&) const = default;
    };
    /** Wishes, which count from the next chunk on, and what is found. For any thread. */
    struct Talk
    {
        std::atomic<float> semitones { 0.0f }, index { 0.0f }, envelope { 1.0f }, protect { 0.33f }, strength { 1.0f }, wanted { 155.0f }, quefrency { 1.0f }, timbre { 1.0f };
        std::atomic<float> silence { -60.0f }; // dB: what is weaker is not said at all
        std::atomic<bool> autotune { false }, proposed { false }, formants { false }, onlyVoice { true };
        std::atomic<int> speaker { 0 };
        std::atomic<float> moved { 0.0f };                 // semitones, with those of Proposed Pitch
        std::array<std::atomic<float>, 512> course {};     // the performer's pitch in Hz for every hundredth of the last seconds, by its number modulo 512
    };

    [[nodiscard]] static std::unique_ptr<RvcMoments> open (const LargeNets::Setup& setup, const RvcVoice& voice, PitchEar ear, Size size, std::shared_ptr<Talk> talk, const Progress& progress, std::string& error);
    /** Another chunk, with the same past: takes a second, for only the generator is opened again. */
    [[nodiscard]] bool setChunk (int frames, std::string& error);
    [[nodiscard]] const Size& getSize() const noexcept { return size; }

    [[nodiscard]] double rate() const override { return voice.kind.rate(); }
    [[nodiscard]] double heardRate() const override { return 16000.0; }
    [[nodiscard]] int step() const override { return size.chunk * hop; }
    [[nodiscard]] int reach() const override { return size.ahead * hop; }
    bool next (const float* heard, float* said, std::string& error) override;
    void reset() override;
    /** Says one chunk for itself, whatever the gate and the index are set to, and tells how long that took: for whoever has to know whether this computer keeps up. Afterwards reset() is due. */
    bool rehearse (double& seconds, std::string& error);

    /** For measurements: seconds that the parts have taken since reset(). */
    struct Spent
    {
        double ear = 0.0, pitch = 0.0, index = 0.0, words = 0.0, sound = 0.0, rest = 0.0;
        int chunks = 0;
    };
    [[nodiscard]] const Spent& spent() const noexcept { return took; }

private:
    static constexpr int kHop = 160, kInner = 192;
    static constexpr int kTold = 8;  // hundredths of what was said that the generator is told again. More change nothing that could be heard
    static constexpr int kJoin = 2;  // hundredths over which two chunks pass into each other
    static constexpr int kNote = 48; // that the pitch is found in
    static constexpr int kPause = 40, kHang = 20; // a pause takes no more than this of the past; so long after the last sound of a voice the gate stays open
    RvcMoments (const LargeNets::Setup& s, const RvcVoice& v, PitchEar e, Size z, std::shared_ptr<Talk> t);
    [[nodiscard]] int all() const noexcept { return kTold + size.chunk + size.ahead; } // frames that the generator makes
    void hearNew (const float* x, int frames);
    /** Whether anybody speaks between what comes out next and the end of what is heard. */
    bool somebodySpeaks (int fresh);
    [[nodiscard]] double keyFor (double hz) const;
    void follow();
    void newNoise (int frames);
    [[nodiscard]] double sung (double hz) const;

    LargeNets nets;
    RvcVoice voice;
    RvcNets own { nets, voice };
    PitchEar which;
    Size size;
    std::shared_ptr<Talk> talk;
    int hop = 480, window = 267; // samples of the voice for a frame; frames that are heard at once
    std::unique_ptr<const RvcIndex> index;
    std::vector<float> who;
    int whose = -1;
    std::unique_ptr<Network> ear, words, sound;
    std::unique_ptr<LivePitch> pitch;
    RumbleFilter rumble;
    FormantShift shift;
    Vad vad;
    LoudnessFollower loudness;
    RvcSource swing;
    Dice dice;

    bool first = true, speaking = false, rehearsing = false;
    bool met = false;                      // somebody has spoken since reset()
    int known = 0;                         // frames of the past that somebody has really said
    int quiet = 0;                         // frames since a voice was last heard, counted at the end of what is heard
    std::int64_t row = 0;                  // number of the first frame that comes out next
    std::vector<float> clean, heardAs;     // the last frames without rumble, at their end the newest; and with other resonances
    std::vector<double> hz;                // the performer's pitch in them, as it is known now
    std::vector<double> powers;            // the mean square of every one of the last frames as it came in
    std::vector<float> latent, grain, swung; // noise of all() frames for the words and for the source; the source of the frames that have been said
    std::array<std::vector<float>, 4> grains; // of RefineGAN
    double before = 0.0, phase = 0.0;      // pitch and phase of the source where the next frame begins
    std::vector<double> lately;            // his pitches of the last ten seconds, for Proposed Pitch
    double key = 0.0;
    bool keyed = false;
    std::vector<float> tail;               // what the last chunk has said about the frames that come now
    Spent took;
};
} // namespace zygote::large
