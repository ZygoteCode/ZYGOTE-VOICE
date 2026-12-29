#pragma once

#include "DSP/Analysis/VoiceTrack.h"
#include "DSP/Synthesis/DirectSynth.h"

#include <functional>
#include <vector>

namespace zygote::voice
{
/** Converts a whole recording with targets that are already known, one per frame of the track. The output is aligned with the
    input and as long. progress (0..1) may return false to stop. Allocates; not for the audio thread. */
bool renderRecording (const float* x, int length, double sampleRate, const Track& track, const std::vector<TargetFrame>& targets, float texture, std::vector<float>& out, const std::function<bool (double)>& progress = {});
} // namespace zygote::voice
