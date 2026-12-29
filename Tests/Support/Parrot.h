#pragma once

#include "Large/Scribe.h"
#include "Support/TinyWeights.h"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <random>

namespace zygote::test
{
/** A small table of word pieces: every byte is one, then "ci", "ao", "ciao", " ciao"; English and Italian. */
inline std::vector<char> parrotTable()
{
    namespace scribe = large::scribe;
    std::vector<char> out;
    const auto add = [&out] (const void* from, std::size_t n) { out.insert (out.end(), static_cast<const char*> (from), static_cast<const char*> (from) + n); };
    const auto number = [&add] (std::uint32_t n) { add (&n, 4); };
    add ("zygote words 1\n", 15);
    std::vector<std::string> pieces;
    for (int i = 0; i < 256; ++i)
        pieces.emplace_back (1, (char) i);
    for (const char* s : { "ci", "ao", "ciao", " ciao" })
        pieces.emplace_back (s);
    number ((std::uint32_t) pieces.size());
    for (const auto& p : pieces)
    {
        out.push_back ((char) p.size());
        add (p.data(), p.size());
    }
    const std::uint16_t pairs[][2] { { 'c', 'i' }, { 'a', 'o' }, { 256, 257 }, { ' ', 258 } };
    number (4);
    add (pairs, sizeof (pairs));
    std::vector<unsigned char> never ((scribe::kPieces + 7) / 8, 0);
    for (int i = scribe::kEnd + 1; i < scribe::kMarks; ++i)
        never[(std::size_t) i / 8] = (unsigned char) (never[(std::size_t) i / 8] | 1 << (i % 8));
    number ((std::uint32_t) scribe::kPieces);
    add (never.data(), never.size());
    number (5);
    add ("en it", 5);
    return out;
}

/** Stand-ins for the scribe's three networks in a folder, as the plug-in installs the real ones. They say "ciao no" in a window that is full of sound and "sì" in one that is mostly empty, half a second
    for every piece (ML/tools/make_tiny_weights.py, parrot). */
inline void installParrot (const std::filesystem::path& folder)
{
    std::filesystem::create_directories (folder);
    const auto write = [&folder] (const std::string& name, const auto& bytes) { std::ofstream (folder / name, std::ios::binary).write (reinterpret_cast<const char*> (bytes.data()), (std::streamsize) bytes.size()); };
    for (const auto* name : large::scribe::kNets)
        for (const char* e : { ".weights", ".txt", ".check" })
            write (std::string (name) + e, std::vector<char> (4, 0));
    write ("scribe_ear.onnx", tiny::parrotEar);
    write ("scribe_open.onnx", tiny::parrotOpening);
    write ("scribe_hand.onnx", tiny::parrotHand);
    write (large::scribe::kTable, parrotTable());
}

/** Noise with one quiet place. */
inline std::vector<float> parrotNoise (double rate, double seconds, double quiet)
{
    std::mt19937 dice (3);
    std::uniform_real_distribution<float> one (-0.2f, 0.2f);
    std::vector<float> x ((std::size_t) (seconds * rate));
    for (std::size_t i = 0; i < x.size(); ++i)
        x[i] = one (dice) * (std::abs ((double) i / rate - quiet) < 0.1 ? 0.001f : 1.0f);
    return x;
}
} // namespace zygote::test
