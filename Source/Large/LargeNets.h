#pragma once

#include "DSP/Engine/Pipeline.h"
#include "Large/Recipe.h"
#include "Large/Signal.h"

#include <array>

namespace zygote::large
{
using voice::PitchHint;
struct Script;

/** HuBERT, RMVPE, BigVGAN, ContentVec, Whisper and CAMPPlus with their official weights, laid down in a folder by install(). They are opened one after the other: a card of
    4 GB holds each of them alone. Not for the audio thread; everything here takes seconds. */
class LargeNets
{
public:
    static constexpr int kContent = 256;
    struct Setup
    {
        std::filesystem::path library, folder; // ONNX Runtime; graphs, tables, checks and weights
        int card = -1, threads = 0;            // see Runtime::Options
    };
    explicit LargeNets (Setup s) : setup (std::move (s)) {}
    [[nodiscard]] const Setup& where() const noexcept { return setup; }

    /** All files of a network are there. */
    [[nodiscard]] bool has (const char* name) const;
    /** The table of a network, which tells one set of weights from another; empty: not installed. */
    [[nodiscard]] std::string table (const char* name) const;

    /** The bytes of a file in the folder; none: it is not there. */
    [[nodiscard]] std::vector<char> beside (const char* file) const;

    /** What is said, for frames of 512 samples at 44.1 kHz: the 256 principal numbers of HuBERT's last layer. x: 16 kHz. */
    [[nodiscard]] bool content (const std::vector<float>& x, int frames, std::vector<std::array<float, (std::size_t) kContent>>& out, const Progress& progress, std::string& error);
    /** What voices of RVC v2 listen to: the 768 numbers of ContentVec's last layer, 50 times a second, one row after the other. x: 16 kHz. */
    [[nodiscard]] bool phones (const std::vector<float>& x, std::vector<float>& rows, const Progress& progress, std::string& error);
    /** What the natural engine listens to: the 768 numbers of the last layer of Whisper small, 50 times a second, one row after the other. x: 16 kHz. ruined: a bad recording is heard with the ear
        that has learnt what the other one would hear in a good one, if it is there; and if somebody has written down what is said (Scribe.h), it hears with the text in its hand. */
    [[nodiscard]] bool words (const std::vector<float>& x, std::vector<float>& rows, const Progress& progress, std::string& error, bool ruined = false, const Script* script = nullptr);
    /** Who speaks, in the 192 numbers of CAMPPlus, the mean over pieces of ten seconds. x: 16 kHz. */
    [[nodiscard]] bool who (const std::vector<float>& x, std::array<float, 192>& out, const Progress& progress, std::string& error);
    /** The pitch every 10 ms, the first value at time 0: Hz (0: nobody sings) and how sure the network is. x: 16 kHz. */
    [[nodiscard]] bool pitch (const std::vector<float>& x, std::vector<voice::PitchHint>& out, const Progress& progress, std::string& error);
    /** What RMVPE answers for so many rows, 360 likelihoods each. */
    [[nodiscard]] static std::vector<voice::PitchHint> hintsOf (const std::vector<float>& likely, int rows);
    /** Sound at 44.1 kHz, 512 samples for every row. */
    [[nodiscard]] bool sound (const MelRows& mel, std::vector<float>& out, const Progress& progress, std::string& error);

    /** One of the folder of this setup by its name; sizes: see Runtime::Options. */
    [[nodiscard]] std::unique_ptr<Network> open (const char* name, std::vector<std::pair<std::string, std::int64_t>> sizes, std::string& error);
    /** Whisper and RMVPE stay open once they have been used, because the voice and the performance are both listened to and opening takes seconds. This closes them, to make room
        for the larger ones. */
    void forget() { kept.clear(); }
    /** Any graph on the device of this setup, its weights beside it. */
    [[nodiscard]] std::unique_ptr<Network> open (const std::filesystem::path& graph, std::vector<std::pair<std::string, std::int64_t>> sizes, std::string& error);

private:
    [[nodiscard]] std::unique_ptr<Network> open (const char* name, const char* size, std::int64_t length, std::string& error);
    /** A network that hears 16 kHz and answers in `width` numbers for every 320 samples, the first one centred at sample 200. */
    [[nodiscard]] bool vectors (const char* name, int width, const std::vector<float>& x, std::vector<float>& rows, const Progress& progress, std::string& error);
    [[nodiscard]] Network* keep (const char* name, std::vector<std::pair<std::string, std::int64_t>> sizes, std::string& error);
    Setup setup;
    std::shared_ptr<const Runtime> runtime;
    std::vector<std::pair<std::string, std::unique_ptr<Network>>> kept;
};
} // namespace zygote::large
