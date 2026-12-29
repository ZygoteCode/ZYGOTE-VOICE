#include "DSP/Analysis/VoiceTrack.h"

#include "DSP/Pitch/PitchDetection/PitchAnalyzer.h"

#include <algorithm>
#include <cmath>
#include <memory>

namespace zygote::voice
{
void PitchCurve::clear() noexcept
{
    time.clear();
    logF0.clear();
    voicings.clear();
    good.clear();
    voicedFlag.clear();
}

void PitchCurve::add (double seconds, double f0, bool voiced, double voicing)
{
    const bool ok = voiced && f0 > 0.0;
    if (ok)
        good.push_back ((int) time.size());
    time.push_back (seconds);
    logF0.push_back (ok ? std::log2 (f0) : 0.0);
    voicings.push_back (voicing);
    voicedFlag.push_back (ok ? 1 : 0);
}

/** Straight lines between voiced decisions, constant outside. */
double PitchCurve::logPitch (double seconds) const noexcept
{
    const auto after = std::lower_bound (good.begin(), good.end(), seconds, [this] (int i, double t) { return time[(std::size_t) i] < t; });
    if (after == good.begin())
        return logF0[(std::size_t) good.front()];
    if (after == good.end())
        return logF0[(std::size_t) good.back()];
    const auto b = (std::size_t) *after, a = (std::size_t) *(after - 1);
    const double u = (seconds - time[a]) / (time[b] - time[a]);
    return logF0[a] + u * (logF0[b] - logF0[a]);
}

PitchCurve::Point PitchCurve::at (double seconds) const noexcept
{
    Point p;
    if (time.empty())
        return p;
    auto i = (std::size_t) (std::lower_bound (time.begin(), time.end(), seconds) - time.begin());
    if (i == time.size() || (i > 0 && seconds - time[i - 1] <= time[i] - seconds))
        --i;
    p.voicing = voicings[i];
    if (voicedFlag[i] == 0 || good.size() < 2)
        return p;
    // A parabola through three points of the frame that will be analysed with it.
    const double middle = logPitch (seconds);
    p.f0 = std::exp2 (middle);
    const double h = std::clamp (0.6 * RepAnalyzer::halfFrame (p.f0), 0.005, 0.03);
    const double before = logPitch (seconds - h), after = logPitch (seconds + h);
    p.slope = (after - before) / (2.0 * h);
    p.curve = (after - 2.0 * middle + before) / (h * h);
    if (std::abs (p.slope) > 12.0 || std::abs (p.curve) > 1000.0) // an octave jump or a line across a pause is no glide
        p.slope = p.curve = 0.0;
    return p;
}

void analyseRecording (const float* x, int length, double sampleRate, const TrackSettings& settings, Track& out)
{
    std::vector<float> voice (x, x + std::max (length, 0));
    for (auto& v : voice)
        v = std::isfinite (v) ? v : 0.0f;
    const double fs = sampleRate;

    PitchCurve curve;
    {
        // The object is large (its fixed trellis): not on the stack.
        const auto analyzer = std::make_unique<tune::PitchAnalyzer>();
        tune::PitchAnalyzerSettings s;
        s.minHz = settings.lowestHz;
        s.maxHz = settings.highestHz;
        s.lookaheadFrames = settings.lookaheadFrames;
        analyzer->prepare (fs, s);
        const int tail = analyzer->getAnalysisDelaySamples() + (int) (0.1 * fs);
        tune::PitchFrame frame;
        for (int i = 0; i < (int) voice.size() + tail; ++i)
        {
            analyzer->pushSample (i < (int) voice.size() ? voice[(std::size_t) i] : 0.0);
            while (analyzer->popFrame (frame))
                curve.add ((double) frame.centreSample / fs, frame.f0Hz, frame.voiced, frame.voicing);
        }
    }

    RepAnalyzer rep;
    rep.prepare (fs);
    const int margin = rep.longestReach() + 8;
    std::vector<float> padded (voice.size() + (std::size_t) (2 * margin), 0.0f);
    std::copy (voice.begin(), voice.end(), padded.begin() + margin);

    const int frames = (int) std::floor (((double) length / sampleRate) / kFrameSeconds + 1.0e-6);
    out.sampleRate = sampleRate;
    out.length = length;
    for (auto* v : { &out.f0, &out.slope, &out.curve, &out.voicing, &out.loudness })
        v->assign ((std::size_t) frames, 0.0f);
    out.envelope.assign ((std::size_t) frames, {});
    out.plain.assign ((std::size_t) frames, {});
    for (int t = 0; t < frames; ++t)
    {
        const auto i = (std::size_t) t;
        const double seconds = frameCentre (t);
        const auto p = curve.at (seconds);
        const int centre = std::min ((int) std::lround (seconds * fs), (int) voice.size());
        rep.analyse (padded.data() + margin + centre, p.f0, p.slope, p.curve, out.envelope[i]);
        rep.plain (padded.data() + margin + centre, out.plain[i]);
        out.f0[i] = (float) p.f0;
        out.slope[i] = (float) p.slope;
        out.curve[i] = (float) p.curve;
        out.voicing[i] = (float) p.voicing;
        out.loudness[i] = loudnessOf (out.envelope[i], p.f0);
    }
}
} // namespace zygote::voice
