#pragma once

#include "Large/LargeNets.h"

#include <memory>
#include <string>
#include <vector>

namespace zygote::large
{
/** Which network hears the pitch, in the order in which the plug-in offers them. */
enum class PitchEar
{
    Rmvpe = 0,
    Fcpe,
    Crepe,
    Swift
};
inline constexpr int kPitchEars = 4;
/** The name of its files in the folder of the big networks. */
[[nodiscard]] const char* fileOf (PitchEar ear) noexcept;

/** What goes wrong above 1040 Hz, where RMVPE hears the octave or the twelfth below: a second look at the recording at half speed tells the octave. Only for files, and only if somebody asks for it (Applio, RMVPE high-register
    correction). */
enum class HighNotes
{
    Off = 0,
    True, // the pitch that is sung, up to a ceiling
    Fold  // half of it where it was wrong, for voices that have never learnt higher ones
};

/** The pitch of whole recordings at 16 kHz: a value for every 160 samples, 0 where nobody sings, as Applio finds it: windows of ten seconds with one second of what is around them, and what lies between them is told only once.
    The networks stay open as long as this lives. */
class WholePitch
{
public:
    /** seconds: about as long as the recordings are. FCPE and SwiftF0 are small enough for the processor; RMVPE hears the whole windows of a long recording on the card, and odd ones on the processor, which takes any length: a card has
        to plan for each of them, and that takes longer than all of the hearing. */
    [[nodiscard]] static std::unique_ptr<WholePitch> open (const LargeNets::Setup& setup, PitchEar ear, double seconds, std::string& error);
    [[nodiscard]] PitchEar which() const noexcept { return ear; }
    [[nodiscard]] bool isForLong() const noexcept { return whole != nullptr; }
    [[nodiscard]] bool hear (const std::vector<float>& x, HighNotes high, double ceiling, std::vector<double>& hz, const Progress& progress, std::string& error);

private:
    PitchEar ear = PitchEar::Rmvpe;
    std::unique_ptr<Network> any, whole;
};

/** The same while it sounds: always the last moment, of the same length. */
class LivePitch
{
public:
    /** frames: of 10 ms that are heard at once; a multiple of 32 for RMVPE. fresh: so many of them are new every time. */
    [[nodiscard]] static std::unique_ptr<LivePitch> open (LargeNets& nets, PitchEar ear, int frames, int fresh, std::string& error);
    /** x: frames x 160 samples. hz: a value for every frame; the first ones are not reliable. */
    [[nodiscard]] bool hear (const std::vector<float>& x, std::vector<double>& hz, std::string& error);
    void reset() { known.clear(); }
    [[nodiscard]] int frames() const noexcept { return count; }
    /** How many frames at the beginning have heard too little to be believed. */
    static constexpr int kEdge = 3;

private:
    PitchEar ear = PitchEar::Fcpe;
    int count = 0, renewed = 0;
    std::unique_ptr<Network> net;
    std::vector<float> known; // CREPE: what it has said about the moments that are not new
};

/** Bins of CREPE, 360 likelihoods for every frame: the likeliest way through them (no more than a quarter of an octave from moment to moment), then the mean around it. Where torchcrepe hides its steps of a fifth of a semitone
    under random numbers, this looks between them. */
[[nodiscard]] std::vector<double> wayThrough (const std::vector<float>& likely, int frames);
/** What SwiftF0 says every 16 ms, laid over frames of 10 ms: octaves that it has lost for a moment are given back, silences stay silent (Applio, SwiftPredictor). */
[[nodiscard]] std::vector<double> overFrames (const std::vector<float>& pitch, const std::vector<float>& sure, int frames, double low = 50.0, double high = 1100.0);
} // namespace zygote::large
