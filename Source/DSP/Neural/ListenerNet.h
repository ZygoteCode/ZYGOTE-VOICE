#pragma once

#include "DSP/Analysis/VoiceTrack.h"
#include "DSP/Neural/CoreNet.h"
#include "DSP/Neural/FrameNet.h"

namespace zygote::voice
{
/** Hears what is said (ML/zvista/net.py, Listener): content vectors from the analysis of the plug-in. */
class ListenerNet : public FrameNet
{
public:
    static constexpr int kInput = 3 * kBands + 4;
    [[nodiscard]] static std::shared_ptr<const ListenerNet> read (const void* data, std::size_t size, std::string& error, bool exact = false);

    /** What the network sees of a frame. top: loudness of the loud frames of this voice (VoiceNormal). */
    static void see (const Envelope& e, const std::array<float, (std::size_t) kBands>& plain, double f0, double voicing, double loudness, double top, float* out) noexcept;
};

/** Content of a whole recording, one vector per frame. */
[[nodiscard]] std::vector<std::array<float, (std::size_t) kContent>> listen (std::shared_ptr<const ListenerNet> net, const Track& track, double top);
} // namespace zygote::voice
