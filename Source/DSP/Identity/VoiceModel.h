#pragma once

#include "DSP/Identity/Performance.h"

#include <cstdint>
#include <functional>
#include <memory>

namespace zygote::voice
{
/** What the operator of a voice leaves over in the reference, sound by sound: it comes back where something alike is said
    (docs/mathematics/identity_operator.md, "Memory"). The sounds lie in mixed order: 11.6 ms each, no sentence among them. */
struct VoiceMemory
{
    static constexpr int kMost = 3000, kBlock = 512; // sounds of a voice; sounds that are summed together
    int count = 0;
    std::vector<std::int8_t> keys;  // [count][256] content in sixteenths
    std::vector<float> lengths;     // squared, of every key
    std::vector<std::int8_t> heard; // how well every sound is heard, 127 = fully; negative: a sound without a pitch
    /** What comes back, in two bytes: large numbers that nearly cancel each other are summed here, and in steps of one byte the sum would be
        wrong by 0.14 dB. Blocks of [high byte, low byte][160][512], filled up with zeros. */
    std::vector<std::int8_t> rest;
    std::vector<float> steps;       // [blocks][high, low][160]: size of one step of `rest`
    [[nodiscard]] int blocks() const noexcept { return (count + kBlock - 1) / kBlock; }
    /** From the content of the sounds and what comes back for each of them ([count][160]). */
    void store (const std::vector<std::array<float, (std::size_t) kContent>>& content, const std::vector<std::int8_t>& how, const std::vector<float>& back);
    /** The keys as the solver and the ear have to see them: in steps of a sixteenth. */
    static float step (float x) noexcept;
    /** The same sound as this voice makes it: the content moves by `share` of the way to the mean of its nearest neighbours among the sounds of the
        reference. Two people hardly ever say a sound the same way, and what is said the way of the performer sounds like the performer. The
        weight of a neighbour is the inverse of its squared distance less that of the first one that is left out: who comes in or goes out
        does so with no weight, and nothing jumps. A few sounds are poor neighbours: with 600 of them (7 s) half of the share is left. */
    static constexpr int kNeighbours = 8;
    void lean (const float* content, bool voiced, float share, float* out) const noexcept;
    /** y += weight * what comes back for this content. */
    void recall (const float* content, float amount, float reach, float weight, float* y) const noexcept;

private:
    using Row = std::array<float, (std::size_t) ((kMost + kBlock - 1) / kBlock * kBlock)>;
    /** Squared distances of all keys to a content, which is brought to steps of a sixteenth first. */
    void distances (const float* content, Row& out) const noexcept;
};

/** The last frames of a stream of answers, for the transport in time. */
class Movement
{
public:
    void reset() noexcept { filled = false; }
    /** y (160) moves around `middle` as voices move. */
    void run (const CoreNet::Finish& f, const float* middle, float* y) noexcept;

private:
    std::array<std::array<float, (std::size_t) kEnvelope>, (std::size_t) kLongestFilter> past {};
    int at = 0;
    bool filled = false;
};

/** A voice as Z-VISTA knows it: a linear operator from the features of the core network to envelopes, a memory of single sounds, and what
    is normal for the voice. No recording is in it. */
struct VoiceModel
{
    std::uint64_t serial = 0; // different for every voice that is built or loaded; 0 = none
    std::shared_ptr<const CoreNet> core; // the operator only makes sense with the features it was fitted to
    std::vector<float> vector;           // kind of voice, steers the core
    std::vector<float> matrix;           // [160][features + 1], common part and transport included
    std::vector<float> doubt;            // inverse of the precision, harmonic part, packed lower triangle: how sure is an answer?
    std::vector<float> surface;          // [128][features + 1], common part included: what a spectrogram of this voice shows beyond its envelopes; or empty
    std::array<float, (std::size_t) kEnvelope> seen {}, middle {}; // bands of the reference; what the voice does on average
    VoiceMemory memory;
    VoiceNormal normal;
    double lowestHz = 0.0, highestHz = 0.0, seconds = 0.0, voicedSeconds = 0.0;
    Steering steering;

    static std::uint64_t nextSerial() noexcept;
    /** The operator alone, before the transport in time. */
    void tell (const float* features, float* out) const noexcept;
    /** Envelopes for these features and this content, at 0 dB relative to the loudness for the pitch that will sound. Frames have to come one
        after the other. */
    void answer (const float* features, const float* content, double sounding, Movement& movement, std::array<float, (std::size_t) kEnvelope>& out) const noexcept;
    /** 0: the reference says nothing about this frame, the answer is that of a common voice. 1: it is certain. */
    [[nodiscard]] float confidence (const float* features) const noexcept;
    /** What the engine for files adds to the spectrogram of the envelopes; only with a surface. */
    void show (const float* features, std::array<float, (std::size_t) kSurface>& out) const noexcept;
};

/** The last steps of an answer: movement, sane levels, 0 dB relative to the loudness for the pitch that will sound. */
void finishAnswer (const CoreNet& core, const float* middle, double sounding, Movement& movement, std::array<float, (std::size_t) kEnvelope>& y) noexcept;

/** One recording of the reference in the form the networks hear it. */
struct ReferenceTake
{
    Track track;
    std::vector<std::array<float, (std::size_t) kContent>> content; // one per frame of the track
    std::vector<float> surface; // [frames][128], or empty: spectrogram of the recording less that of its own envelopes (Large/Surface.h)
};

/** What a voice is worth, measured on parts of the recordings that it was not fitted to. Errors in dB per band. */
struct FitReport
{
    bool measured = false;    // from half a minute of voice on
    double heldOut = 0.0;     // error on sentences that were kept back
    double common = 0.0;      // error of the common voice on the same sentences: what everybody has in common
    double doubling = 0.0;    // how much lower the error became with the last doubling of the material: what the next one may bring
    double holdHarmonic = 1.0, holdNoise = 1.0; // the strictness of the prior that was best for this voice
};

/** Fits the operator and its memory (docs/mathematics/identity_operator.md). hold: precision of the prior, 1 = as trained; more keeps the voice
    nearer to the common one. With a report and enough voice the strictness is found by cross-validation: five parts, each told by
    a voice that has not heard it. Null with a message when there is too little voice. */
[[nodiscard]] std::shared_ptr<const VoiceModel> buildVoice (std::shared_ptr<const CoreNet> core, const std::vector<ReferenceTake>& takes, double hold, std::string& error, const std::function<bool (double)>& progress = {}, FitReport* report = nullptr);

/** The last band with any sound in it, for both halves of the envelope: 0 where a codec or a small microphone has left nothing. */
void bandsSeen (const std::vector<ReferenceTake>& takes, std::array<float, (std::size_t) kEnvelope>& seen);
} // namespace zygote::voice
