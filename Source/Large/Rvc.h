#pragma once

#include "Large/LargeNets.h"

namespace zygote::large
{
/** A voice that somebody has trained with RVC v2 or Applio: which of our graphs fits its .pth (ML/zvista/rvc.py). */
struct RvcKind
{
    std::string graph; // "rvc32", "rvc40" or "rvc48"
    int rate = 0;
    static constexpr const char* kGraphs[] = { "rvc32", "rvc40", "rvc48" };
    /** Empty with a message when the file is none, or one of a kind that is not known here (version 1, without pitch, other generators). */
    [[nodiscard]] static std::optional<RvcKind> of (const std::filesystem::path& file, std::string& error);
};

/** The sounds that such a voice was trained with (.index: faiss, "IVF,Flat"): what is said moves towards them, as with our own Accent. */
class RvcIndex
{
public:
    [[nodiscard]] static std::unique_ptr<const RvcIndex> read (const std::filesystem::path& file, std::string& error);
    /** x (768): share of the way to the mean of its eight nearest neighbours, each by the inverse square of its squared distance. */
    void lean (float* x, float share) const;
    [[nodiscard]] std::size_t size() const noexcept { return vectors.size() / kWidth; }
    static constexpr std::size_t kWidth = 768;

private:
    std::size_t probes = 1;
    std::vector<float> centres, vectors;  // vectors lie list after list
    std::vector<std::size_t> first;       // of every list, and the end
};

struct RvcSettings
{
    double semitones = 0.0;
    double neighbours = 0.6; // share of the way to the sounds of the index
    double protect = 0.33;   // sounds without a pitch: so much of the way at most (0.5: all of it)
};

/** The voice says or sings what is said in x (16 kHz). folder: graph and weights of the voice. out: at `rate`, as long as x. The steps are those of RVC; the
    pitch comes from RMVPE, the sine under the generator runs in double precision, and long files are done in pieces that pass into each other. */
[[nodiscard]] bool convertWithRvc (LargeNets& nets, const std::filesystem::path& folder, const RvcKind& kind, const RvcIndex* index, std::vector<float> x, const RvcSettings& settings, std::vector<float>& out, const Progress& progress, std::string& error);
} // namespace zygote::large
