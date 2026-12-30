#pragma once

#include "Large/LargeNets.h"

namespace zygote::large
{
/** Audio cleanup before a voice of RVC, as Applio offers it for files. */
enum class Cleanup
{
    Off = 0,
    Light, // spectral reduction: the filter "afftdn" of FFmpeg, which follows the noise by itself
    Speech // DeepFilterNet3, three small networks that know speech; music and held notes may suffer
};
/** The files of DeepFilterNet3 lie in this folder below that of the big networks. */
inline constexpr const char* kSpeechCleaner = "DeepFilterNet3";
[[nodiscard]] bool hasSpeechCleaner (const LargeNets& nets);
/** decibels: what goes at the most, 1 to 30. x keeps its rate and its length. */
[[nodiscard]] bool cleanUp (LargeNets& nets, Cleanup how, double decibels, std::vector<float>& x, double rate, const Progress& progress, std::string& error);
/** The two at their own rate, 48 kHz, in time with what they are given. For tests. */
void cleanLightly (std::vector<float>& x, double decibels);
[[nodiscard]] bool cleanSpeech (LargeNets& nets, std::vector<float>& x, const Progress& progress, std::string& error);
} // namespace zygote::large
