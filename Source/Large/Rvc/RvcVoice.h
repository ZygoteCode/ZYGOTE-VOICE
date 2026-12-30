#pragma once

#include "Large/Recipe.h"

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace zygote::weights
{
class TensorFile;
}

namespace zygote::large
{
/** What somebody has trained with RVC (version 1 or 2) or with Applio, as its .pth tells it, and which of our graphs fit (ML/zvista/rvc.py). */
struct RvcKind
{
    enum class Make
    {
        Hifi,  // HiFi-GAN with a sine under the voice: nearly all of them
        Plain, // the same without: a voice that was trained without a pitch
        Mrf,   // MRF HiFi-GAN and
        Refine // RefineGAN, both of Applio
    };
    int version = 2;
    Make make = Make::Hifi;
    std::string stages = "48"; // of its generator: "24", "32", "40", "48", and "32a", "48a" for those of version 1
    int speakers = 1;
    std::string embedder;      // what it has learnt to hear with, if its file says so: "contentvec", "spin", "spin-v2", ..
    bool lastLayer = false;    // version 1 hears the ninth layer; what Applio trained of it, the last one
    std::string about;         // for people: "100 epochs", ..

    [[nodiscard]] bool pitch() const noexcept { return make != Make::Plain; }
    [[nodiscard]] int rate() const noexcept;                  // of its sound
    [[nodiscard]] std::vector<int> rates() const;             // of the stages; their product is rate() / 100
    [[nodiscard]] int hop() const noexcept { return rate() / 100; } // samples for a frame of 10 ms
    [[nodiscard]] int width() const noexcept { return version == 1 ? 256 : 768; } // numbers that tell what is said
    [[nodiscard]] int sines() const noexcept { return make == Make::Mrf ? 9 : make == Make::Plain ? 0 : 1; }
    [[nodiscard]] std::string words() const; // names of its two graphs
    [[nodiscard]] std::string sound() const;
    [[nodiscard]] static const char* nameOf (Make m) noexcept;       // "hifi", ..
    [[nodiscard]] static std::optional<Make> makeOf (const std::string& name) noexcept;
    /** Both graphs exist for it. */
    [[nodiscard]] bool isKnown() const;
    [[nodiscard]] bool operator== (const RvcKind&) const = default;

    /** Null with a message when the file is no finished voice, or one of a kind that is not known here. */
    [[nodiscard]] static std::optional<RvcKind> of (const std::filesystem::path& file, std::string& error);
    /** As lines of text, for the folder of the voice, and back. */
    [[nodiscard]] std::string text() const;
    [[nodiscard]] static std::optional<RvcKind> read (const std::string& text);
};

/** The bytes of a graph or a table of ours by its name (Models/large/rvc.zip); empty: there is none. */
using RvcPart = std::function<std::string (const std::string& name)>;
/** Lays a finished voice down in a folder of its own: words.*, sound.*, who.bin and kind.txt. It is read as numbers only; nothing in it is ever executed. */
[[nodiscard]] bool addRvcVoice (const std::filesystem::path& pth, const RvcKind& kind, const std::filesystem::path& folder, const RvcPart& part, const Progress& progress, std::string& error);
/** Puts the graphs of this build beside the numbers of a voice, where others lie there. */
bool renewRvcGraphs (const RvcKind& kind, const std::filesystem::path& folder, const RvcPart& part);
/** So many bytes a voice takes. */
[[nodiscard]] std::uint64_t sizeOfRvcVoice (const RvcKind& kind, const RvcPart& part);

/** The sounds that such a voice was trained with (.index of faiss, "IVF,Flat" or "Flat"): what is said moves towards them. */
class RvcIndex
{
public:
    /** width: 768, or 256 for voices of version 1. */
    [[nodiscard]] static std::unique_ptr<const RvcIndex> read (const std::filesystem::path& file, int width, std::string& error);
    /** share of the way to the mean of the eight nearest neighbours, each by the inverse square of its squared distance. The neighbours are looked for as faiss does it: in the lists whose middles are nearest. */
    void lean (float* x, float share) const;
    /** The same for `count` rows at once that follow each other in time, with the neighbours that are the nearest of all, as Applio's live engine has it. whole: really everybody is looked at, where otherwise lists that lie
        far off are left out. */
    void leanAll (float* x, int count, float share, bool whole = false) const;
    [[nodiscard]] std::size_t size() const noexcept { return vectors.size() / width; }

private:
    struct Near
    {
        float far = 0.0f;
        std::size_t which = 0;
        [[nodiscard]] bool operator< (const Near& o) const noexcept { return far < o.far; }
    };
    void move (float* x, float share, const std::vector<Near>& near) const;
    std::size_t width = 768, probes = 1;
    std::vector<float> centres, vectors;  // vectors lie list after list
    std::vector<float> squares, middles;  // of the length of every vector, and of every centre
    std::vector<std::size_t> first;       // of every list, and the end
};
} // namespace zygote::large
