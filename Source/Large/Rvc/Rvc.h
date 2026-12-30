#pragma once

#include "Large/Rvc/RvcEars.h"
#include "Large/Rvc/RvcTools.h"
#include "Large/Rvc/RvcVoice.h"

namespace zygote::large
{
/** Where a voice lies and with which ear it hears. */
struct RvcVoice
{
    RvcKind kind;
    std::filesystem::path folder; // its graphs and numbers: words.*, sound.*, who.bin
    std::filesystem::path index;  // or empty
    std::filesystem::path ear;    // the folder with contentvec.*, or with another network of the same shape under the same names
    [[nodiscard]] bool operator== (const RvcVoice&) const = default;
};

/** Everything that Applio lets somebody choose for a file. The numbers are its own defaults. */
struct RvcSettings
{
    double semitones = 0.0;
    double index = 0.75;    // Search Feature Ratio: share of the way to the sounds of the index
    double envelope = 1.0;  // Volume Envelope: 0 takes the loudness of the original, 1 leaves that of the voice
    double protect = 0.5;   // Protect Voiceless Consonants: so much of that way where nobody sings; 0.5: all of it, as everywhere
    PitchEar ear = PitchEar::Rmvpe;
    int speaker = 0;
    bool autotune = false, proposed = false, formants = false;
    double strength = 1.0;                // of Autotune
    double wanted = 155.0;                // Proposed Pitch, hertz
    double quefrency = 1.0, timbre = 1.0; // of the formants
    HighNotes high = HighNotes::Off;
    double ceiling = 1250.0;
    double longest = 41.0; // seconds that are heard at once, as there; a card with little memory needs shorter pieces
    bool formula = false; // for comparisons with the laboratory: numbers of a formula in place of chance
};

/** The networks of one voice. */
class RvcNets
{
public:
    explicit RvcNets (LargeNets& n, const RvcVoice& v) : nets (n), voice (v) {}
    /** Everything that a voice needs lies there. */
    [[nodiscard]] static bool isThere (const RvcVoice& voice);
    [[nodiscard]] static bool hasEar (const std::filesystem::path& folder, const RvcKind& kind);
    /** 256 numbers of this speaker. */
    [[nodiscard]] bool who (int speaker, std::vector<float>& row, std::string& error) const;
    /** live: the graphs that reckon in 16 bits on a card. A size of 0: any, which a card reckons a little slower with, but it need not be opened again. */
    [[nodiscard]] std::unique_ptr<Network> openEar (std::int64_t samples, bool live, std::string& error);
    [[nodiscard]] std::unique_ptr<Network> openWords (int frames, bool live, std::string& error);
    [[nodiscard]] std::unique_ptr<Network> openSound (int frames, bool live, std::string& error);
    /** What is said, 50 times a second: rows of kind.width() numbers. */
    [[nodiscard]] bool hear (Network& ear, const std::vector<float>& x, std::vector<float>& rows, std::string& error) const;

    /** Of RefineGAN: rows of noise at the rates of its four stages, for so many frames. */
    static constexpr int kGrainRows = 32, kGrainMore = 240;

private:
    [[nodiscard]] std::unique_ptr<Network> open (const std::filesystem::path& folder, const char* name, const char* light, std::vector<std::pair<std::string, std::int64_t>> sizes, std::string& error);
    LargeNets& nets;
    const RvcVoice& voice;
};

/** Whole recordings, one after the other. The networks are opened side by side and stay open until another voice is wanted: opening one takes a second or two on a card, hearing ten seconds with it a twentieth of one. Where there is
    little memory they are opened one after the other instead. */
class RvcWorkshop
{
public:
    explicit RvcWorkshop (LargeNets::Setup s);
    /** The voice says or sings what is said in x (16 kHz, already without noise if that is wanted), as Applio's own way through a file does it, step by step (docs/architecture/rvc.md). out: at the rate of the voice, as long as x. */
    [[nodiscard]] bool convert (const RvcVoice& voice, std::vector<float> x, const RvcSettings& settings, std::vector<float>& out, const Progress& progress, std::string& error);
    [[nodiscard]] const LargeNets::Setup& where() const noexcept { return setup; }
    /** Closes all networks. */
    void clear();

private:
    /** One of the networks, opened when it is wanted. */
    struct Tool
    {
        std::unique_ptr<Network> net;
        std::string trouble;
    };
    [[nodiscard]] bool openAll (const RvcSettings& s, double seconds, const Progress& progress, std::string& error);
    LargeNets::Setup setup;
    bool roomy = true; // all of them have room at once, as long as none of them has heard long pieces
    RvcVoice voice;    // of words, sound and index; and the ear is that of its kind
    std::unique_ptr<const RvcIndex> index;
    bool indexed = false;
    int frames = 0; // that the generator makes at once; 0: any number
    std::unique_ptr<WholePitch> pitch;
    Tool ear, words, sound;
};
/** Once. */
[[nodiscard]] bool convertWithRvc (const LargeNets::Setup& setup, const RvcVoice& voice, std::vector<float> x, const RvcSettings& settings, std::vector<float>& out, const Progress& progress, std::string& error);
} // namespace zygote::large
