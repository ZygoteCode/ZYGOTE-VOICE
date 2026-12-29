#include "Large/LargeEngine.h"

#include "DSP/Engine/OfflineRender.h"

#include <algorithm>
#include <cmath>

namespace zygote::large
{
std::vector<float> soundFrom (const std::vector<voice::TargetFrame>& targets)
{
    // The direct synthesis on a silent recording: where there is nothing to be raised everything is made anew.
    voice::Track track;
    track.sampleRate = 44100.0;
    for (const auto& t : targets)
    {
        track.f0.push_back ((float) t.f0);
        track.slope.push_back (t.f0 > 0.0 ? (float) (t.slope / (t.f0 * 0.693147180559945)) : 0.0f);
        track.curve.push_back (0.0f);
    }
    const std::vector<float> silence (targets.size() * 512, 0.0f);
    std::vector<float> out;
    (void) voice::renderRecording (silence.data(), (int) silence.size(), 44100.0, track, targets, 0.0f, out);
    return out;
}

bool renew (LargeNets& nets, const Lane& lane, double texture, double sampleRate, std::size_t length, std::vector<float>& out, const Progress& progress, std::string& error)
{
    if (lane.targets == nullptr || lane.targets->empty())
    {
        error = "There is nothing to be made anew.";
        return false;
    }
    auto mel = melForSound (soundFrom (*lane.targets));
    if (lane.surface != nullptr)
        for (std::size_t t = 0; t < std::min (lane.surface->size(), mel.rows.size() / (std::size_t) voice::kSurface); ++t)
            for (std::size_t c = 0; c < (std::size_t) voice::kSurface; ++c)
                mel.rows[t * (std::size_t) voice::kSurface + c] += (*lane.surface)[t][c];
    if (texture > 0.0 && lane.heard != nullptr)
    {
        const auto grain = melForSound (resample (*lane.heard, sampleRate, 44100.0));
        const auto a = (float) std::min (texture, 1.0);
        for (std::size_t i = 0; i < std::min (mel.rows.size(), grain.rows.size()); ++i)
            mel.rows[i] += a * (grain.rows[i] - mel.rows[i]);
    }
    std::vector<float> y;
    if (! nets.sound (mel, y, progress, error))
        return false;
    out = resample (y, 44100.0, sampleRate);
    out.resize (length, 0.0f);
    return true;
}
} // namespace zygote::large
