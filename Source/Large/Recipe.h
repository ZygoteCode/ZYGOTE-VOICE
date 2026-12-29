#pragma once

#include "Large/Runtime.h"

#include <functional>
#include <optional>
#include <span>

namespace zygote::large
{
/** What we know of a network that others have published: where its official file lies, and which of its numbers belongs where in our graph.
    The plug-in brings the graph and this table, never the numbers (docs/architecture/large_engine.md). */
struct Recipe
{
    struct Piece
    {
        std::uint64_t at = 0, count = 0; // place in bytes, numbers
        int axis = -1;                   // -1: as it stands; otherwise direction times length, a length for every index of this axis
        bool part = false;               // only the first `count` numbers of a longer tensor
        bool half = false;               // laid down as numbers of 16 bits
        std::string tensor, length;
        [[nodiscard]] bool operator== (const Piece&) const = default;
    };
    std::string name, file, page, url, sha256, licence;
    std::uint64_t bytes = 0, size = 0; // of the official file, of the numbers as the graph wants them
    std::vector<std::vector<std::int64_t>> inputs; // shapes of the check
    std::vector<std::int64_t> output;              // of the answer, or of its first rows
    std::vector<Piece> pieces;

    [[nodiscard]] static std::optional<Recipe> read (std::string name, std::string_view text);
};

/** A number of 16 bits, rounded to the nearest, to even when both are as near. */
[[nodiscard]] std::uint16_t halfOf (float v) noexcept;

/** Told how far the work is, 0 to 1; false stops it. */
using Progress = std::function<bool (double)>;

/** The fingerprint is the first thing that is looked at. Then the numbers are laid down as `weights`, which only appears when it is whole. */
[[nodiscard]] bool install (const Recipe& recipe, const std::filesystem::path& official, const std::filesystem::path& weights, const Progress& progress, std::string& error);

/** The second half of install() alone, for a file that has no official fingerprint because its owner has trained it himself. */
[[nodiscard]] bool layDown (const Recipe& recipe, const std::filesystem::path& file, const std::filesystem::path& weights, const Progress& progress, std::string& error);

/** How far the answers of a graph are from those of the laboratory. */
struct Distance
{
    double worst = 0.0, loudest = 0.0; // the largest difference of one number, and the largest answer
    double share = 0.0;                // root of the mean square difference, of the root of the mean square answer; 1e9 where something is no number
    /** Worked out with 32 bits, on the processor or on a card, all come out nearly the same. */
    [[nodiscard]] bool same() const { return worst < 0.01 * (loudest > 1.0 ? loudest : 1.0); }
    /** With 16 bits, as graphics cards do it, single numbers may be off by a lot and the whole by little: on an RTX 2060 our networks lie between 0.0001 and 0.14, the ears farthest, because what they
        hear in the check is no voice (with voices 0.02). What does not work gives other numbers altogether: 1 and more. */
    [[nodiscard]] bool close() const { return share < 0.3; }
};
/** Runs a graph on the numbers of its check (input, then the answers of the laboratory). */
[[nodiscard]] bool check (Network& network, const Recipe& recipe, std::span<const float> numbers, Distance& far, std::string& error);
} // namespace zygote::large
