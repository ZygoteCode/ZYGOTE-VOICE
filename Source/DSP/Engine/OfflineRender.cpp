#include "DSP/Engine/OfflineRender.h"

#include <algorithm>
#include <cmath>
#include <memory>

namespace zygote::voice
{
bool renderRecording (const float* x, int length, double sampleRate, const Track& track, const std::vector<TargetFrame>& targets, float texture, std::vector<float>& out, const std::function<bool (double)>& progress)
{
    RepAnalyzer rep;
    rep.prepare (sampleRate);
    Decomposer source;
    source.prepare (sampleRate);
    const auto synth = std::make_unique<DirectSynth>();
    synth->prepare (sampleRate);
    synth->setTexture (texture);
    const int size = synth->shaper.size(), hop = synth->shaper.hop(), margin = rep.longestReach() + 8 + size;
    std::vector<float> voice ((std::size_t) (length + 2 * margin), 0.0f), rest (voice.size(), 0.0f), breath (voice.size(), 0.0f), result (voice.size(), 0.0f);
    Breath wind;
    for (int i = 0; i < length; ++i)
        voice[(std::size_t) (margin + i)] = std::isfinite (x[i]) ? x[i] : 0.0f;

    // Frames of the track, and silence before and after them, so that the ends are treated like everything else.
    const int frames = std::min (track.frames(), (int) targets.size());
    std::vector<int> centres;
    std::vector<NoiseShaper::Gains> gains, fresh;
    std::vector<bool> lost;
    auto before = std::make_unique<PartialFrame>(), now = std::make_unique<PartialFrame>();
    before->f0 = 0.0;
    before->silence();
    Envelope own;
    TargetFrame target;
    int from = -size;
    for (int t = 0;; ++t)
    {
        const int c = std::min ((int) std::lround (frameCentre (t) * sampleRate), length + size);
        const bool inside = t < frames;
        const auto i = (std::size_t) std::clamp (t, 0, std::max (frames - 1, 0));
        now->silence();
        now->f0 = 0.0;
        own.clear();
        target.f0 = 0.0;
        target.envelope = own;
        if (inside)
        {
            rep.analyse (voice.data() + margin + c, track.f0[i], track.slope[i], track.curve[i], own, now.get());
            target = targets[i];
        }
        now->seconds = c / sampleRate;
        PhasePath path;
        source.frame (*now, path, voice.data() + margin + from, rest.data() + margin + from, c - from);
        wind.fill (path, before->f0 > 0.0 && now->f0 > 0.0, breath.data() + margin + from, c - from);
        synth->partials (*before, *now, path, own, target, result.data() + margin + from, c - from);
        centres.push_back (c);
        DirectSynth::gainsFor (own, target.envelope, gains.emplace_back());
        lost.push_back (synth->newBreathFor (own, target.envelope, fresh.emplace_back()));
        std::swap (before, now);
        from = c;
        if (progress && t % 32 == 0 && ! progress (0.9 * from / (length + size)))
            return false;
        if (c >= length + size)
            break;
    }
    std::size_t k = 0;
    for (int middle = -size / 2; middle < length + size / 2; middle += hop)
    {
        while (k + 1 < centres.size() && centres[k + 1] <= middle)
            ++k;
        const auto between = [&] (const std::vector<NoiseShaper::Gains>& of) {
            if (middle <= centres.front())
                return of.front();
            if (k + 1 >= centres.size())
                return of.back();
            const float u = (float) (middle - centres[k]) / (float) (centres[k + 1] - centres[k]);
            NoiseShaper::Gains x;
            for (std::size_t b = 0; b < x.size(); ++b)
                x[b] = of[k][b] + u * (of[k + 1][b] - of[k][b]);
            return x;
        };
        synth->shaper.window (rest.data() + margin + middle - size / 2, between (gains), result.data() + margin + middle - size / 2);
        if (lost[k] || lost[std::min (k + 1, lost.size() - 1)])
            synth->shaper.window (breath.data() + margin + middle - size / 2, between (fresh), result.data() + margin + middle - size / 2);
    }
    out.assign (result.begin() + margin, result.begin() + margin + length);
    if (progress)
        progress (1.0);
    return true;
}
} // namespace zygote::voice
