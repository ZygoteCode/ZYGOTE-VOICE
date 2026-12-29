#pragma once

#include "Large/Natural.h"

#include <juce_core/juce_core.h>

namespace zygote::voices
{
constexpr const char* kHeard = ".heard"; // beside a voice: what the natural engine has heard of it

/** What the natural engine knows of a voice of the library: from its recordings, or from what it has heard of them before, which lies beside the voice and goes with it (VoiceLibrary::destroy). */
[[nodiscard]] juce::Result naturalVoiceOf (large::LargeNets& nets, const juce::File& voice, large::NaturalVoice& out, const large::Progress& progress);
} // namespace zygote::voices
