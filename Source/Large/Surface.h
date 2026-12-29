#pragma once

#include "DSP/Analysis/VoiceTrack.h"

#include <vector>

namespace zygote::large
{
/** What the spectrogram of a recording shows beyond the sound that is made from its own pitch and envelopes: 128 numbers for every frame of the track,
    natural logarithm. A part of it belongs to all voices (what the envelopes cannot say), a part to this one: both follow from what is said, and
    are told by a matrix like the envelopes themselves (docs/architecture/large_engine.md). */
[[nodiscard]] std::vector<float> surfaceOf (const std::vector<float>& x, double sampleRate, const voice::Track& track);
} // namespace zygote::large
