#include "DSP/Engine/Conversion.h"

#include <algorithm>
#include <cmath>

namespace zygote::voice
{
Answers askVoice (const VoiceModel& voice, const ReferenceTake& source, const VoiceNormal& normal, const std::vector<double>& ratio, float accent)
{
    const auto& core = *voice.core;
    const auto& t = source.track;
    const int frames = t.frames();
    Answers out;
    out.envelope.resize ((std::size_t) frames);
    out.confidence.resize ((std::size_t) frames);
    CoreStream stream;
    stream.prepare (voice.core);
    PerformanceReader reader;
    CoreInput in;
    std::vector<float> phi ((std::size_t) core.featureCount);
    Movement movement;
    // What is said, as this voice says it.
    auto& said = out.said;
    said.resize ((std::size_t) frames);
    for (std::size_t k = 0; k < said.size(); ++k)
        if (k < source.content.size())
            voice.memory.lean (source.content[k].data(), t.f0[k] > 0.0, accent, said[k].data());
    for (int i = 0; i < frames + core.lookahead; ++i)
    {
        const bool inside = i < frames;
        if (inside)
        {
            const auto k = (std::size_t) i;
            in.content = said[k];
            reader.read (t.f0[k], t.slope[k], t.voicing[k], t.loudness[k], styleOf (t.envelope[k], t.f0[k]), normal, t.f0[k] * ratio[k], in.performance);
        }
        const int at = stream.push (inside ? &in : nullptr, voice.steering, phi.data());
        if (at < 0 || at >= frames)
            continue;
        const auto k = (std::size_t) at;
        voice.answer (phi.data(), said[k].data(), t.f0[k] * ratio[k], movement, out.envelope[k]);
        out.confidence[k] = voice.confidence (phi.data());
    }
    return out;
}

std::vector<TargetFrame> targetsFrom (const Answers& answers, const Track& t, const std::vector<double>& ratio)
{
    std::vector<TargetFrame> out ((std::size_t) t.frames());
    for (std::size_t i = 0; i < out.size(); ++i)
    {
        auto& f = out[i];
        f.f0 = t.f0[i] * ratio[i];
        f.slope = f.f0 * 0.693147180559945 * t.slope[i];
        for (std::size_t b = 0; b < (std::size_t) kBands; ++b)
        {
            f.envelope.harmonic[b] = answers.envelope[i][b] + t.loudness[i];
            f.envelope.noise[b] = answers.envelope[i][b + (std::size_t) kBands] + t.loudness[i];
        }
    }
    return out;
}
} // namespace zygote::voice
