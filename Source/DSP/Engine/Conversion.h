#pragma once

#include "DSP/Engine/OfflineRender.h"
#include "DSP/Identity/VoiceModel.h"

namespace zygote::voice
{
/** The answers of the core for a whole recording: one envelope per frame, at 0 dB relative to the loudness, for the pitch that will
    sound, with the certainty of each. ratio: sounding pitch over the source's. */
struct Answers
{
    std::vector<std::array<float, (std::size_t) kEnvelope>> envelope;
    std::vector<float> confidence;
    std::vector<std::array<float, (std::size_t) kContent>> said; // the content as the voice says it (VoiceMemory::lean)
};
[[nodiscard]] Answers askVoice (const VoiceModel& voice, const ReferenceTake& source, const VoiceNormal& normal, const std::vector<double>& ratio, float accent = 0.6f);

/** Targets that give the source the envelopes of the voice at the loudness of the performance. */
[[nodiscard]] std::vector<TargetFrame> targetsFrom (const Answers& answers, const Track& source, const std::vector<double>& ratio);
} // namespace zygote::voice
