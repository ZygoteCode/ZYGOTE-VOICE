#include "DSP/Engine/Restorer.h"

#include "DSP/Identity/Performance.h"
#include "DSP/Representation/RepAnalyzer.h"
#include "DSP/Synthesis/DirectSynth.h"

#include <algorithm>
#include <cmath>

namespace zygote::voice
{
#include "DSP/Engine/StudioTable.inc"

namespace
{
constexpr auto K = (std::size_t) kBands;
float keepFor (double seconds) noexcept { return (float) std::exp (-kFrameSeconds / seconds); }
constexpr float kUsual = 12.0f; // dB squared: the doubt at which the recording and the network count the same when the knob is half way to the network
} // namespace

StudioColour studioColour (double logPitch, bool singing) noexcept
{
    StudioColour c;
    const auto p = (float) std::clamp (logPitch - 7.6, -1.2, 1.5), s = singing ? 1.0f : 0.0f;
    for (std::size_t k = 0; k < 3; ++k)
        for (std::size_t b = 0; b < K; ++b)
        {
            c.mean[k][b] = kStudioMean[k][b] + p * kStudioPitch[k][b] + s * kStudioSong[k][b];
            c.spread[k][b] = kStudioSpread[k][b];
            c.most[k][b] = kStudioMost[k][b];
        }
    return c;
}

void Restorer::reset() noexcept
{
    shown.fill (0.0f);
    middle.fill (0.0f);
    square.fill (0.0f);
    asked.fill (0.0f);
    swing.fill (0.0f);
    wrong.fill (0.0f);
    alive = seen = pictured = proven = {};
    colour = {};
    curve.fill (0.0f);
    over.fill (0.0f);
    there.fill (-100.0f);
    level = lift = 0.0f;
    levels = lifts = {};
    knownPitch = -1.0;
}

double Restorer::edge() const noexcept
{
    for (std::size_t b = K; b-- > 0;)
        if (there[b] > kNoiseFloor + 6.0f)
            return bandAxis().centre[b];
    return 0.0;
}

void Restorer::mend (const Envelope& came, const Frame& f, const float* change, const float* doubt, const MendSettings& s, Envelope& out) noexcept
{
    static const float keep = keepFor (3.0);
    const auto base = (float) MenderNet::base (f.loudness, f.top);
    const bool voiced = f.f0 > 0.0;
    const float heard = 1.0f / (1.0f + std::exp (-(float) (f.loudness - f.top + 25.0) / 3.0f));
    Curve x, y;
    for (std::size_t b = 0; b < K; ++b)
    {
        x[b] = std::max (came.harmonic[b] - base, kFloor);
        x[b + K] = std::max (came.noise[b] - base, kNoiseFloor);
    }
    {
        const float now = pictured[0].take (heard, keep);
        for (std::size_t b = 0; b < K; ++b)
            there[b] += now * (std::max (x[b + K], voiced ? x[b] - 25.0f : kNoiseFloor) - there[b]);
    }
    y = x;
    if (! s.on)
    {
        out = came;
        shown.fill (0.0f);
        return;
    }
    if (change != nullptr && s.amount > 0.0)
    {
        // Up to the middle of the knob: two witnesses, each weighed by how sure it is. The recording is believed less and less.
        const double a = std::min (1.0, 2.0 * s.amount);
        const float trust = a < 1.0 ? kUsual * (float) (a / (1.0 - a)) : 0.0f;
        const auto lively = (float) std::clamp (2.0 * s.amount - 1.0, 0.0, 1.0);
        // No change without proof: what the network asks for has to be larger than what it may be wrong by, or a band that is fine gets the noise of a guess.
        // Over some seconds a constant colour is proven sooner than a movement (its error averages out over about ten sounds). Where the recording has
        // nothing there is nothing to be protected, and towards the clean end of the knob the proof is asked for less and less.
        std::array<float, 2> now;
        for (std::size_t part = 0; part < 2; ++part)
            now[part] = proven[part].take (part == 0 && ! voiced ? 0.0f : heard, keep);
        for (std::size_t i = 0; i < y.size(); ++i)
        {
            const float v = std::exp (doubt[i]), d = change[i] - asked[i], in = now[i / K];
            asked[i] += in * d;
            swing[i] += in * (d * (change[i] - asked[i]) - swing[i]);
            wrong[i] += in * (v - wrong[i]);
            const float slow = asked[i] * asked[i] / (asked[i] * asked[i] + 0.1f * wrong[i] + 1.0e-6f), quick = swing[i] / (swing[i] + wrong[i] + 1.0e-6f);
            const float gone = DirectSynth::newShare (y[i] + change[i] + base - (i < K ? came.harmonic[i] : came.noise[i - K]));
            const float free = gone + (1.0f - gone) * lively;
            const float d2 = (slow + (1.0f - slow) * free) * asked[i] + (quick + (1.0f - quick) * free) * (change[i] - asked[i]);
            y[i] += (a < 1.0 ? trust / (trust + v) : 1.0f) * d2;
        }
        // Beyond it: a most likely value moves less than real voices do, by exactly the part that the network could not know. That part of the variance
        // is given back to the movement that there is: the shortest way from the likely to the lively (transport between two bells of the same middle).
        for (std::size_t part = 0; part < 2; ++part)
        {
            const float in = alive[part].take (part == 0 && ! voiced ? 0.0f : heard, keep);
            const float known = std::min (1.0f, alive[part].weight / 120.0f); // after a second and a half of voice
            for (std::size_t i = part * K; i < (part + 1) * K; ++i)
            {
                const float d = y[i] - middle[i];
                middle[i] += in * d;
                square[i] += in * (d * (y[i] - middle[i]) - square[i]);
                if (lively > 0.0f)
                    y[i] += known * lively * (std::min (2.0f, std::sqrt (1.0f + std::exp (doubt[i]) / (square[i] + 1.0f))) - 1.0f) * (y[i] - middle[i]);
            }
        }
        // What is made anew has a level of its own.
        const auto less = (float) (-20.0 * std::log10 (std::max (s.lost, 1.0e-3)));
        if (less > 0.0f)
            for (std::size_t i = 0; i < y.size(); ++i)
                if (const float gain = y[i] - x[i], fresh = DirectSynth::newShare (y[i] + base - (i < K ? came.harmonic[i] : came.noise[i - K])); fresh > 0.0f && gain > 0.0f)
                    y[i] -= fresh * (s.lost <= 0.0 ? gain : std::min (gain, less));
    }
    enhance (f, heard, s.enhance, y);

    // The loud frames together stay as loud as they were.
    for (std::size_t b = 0; b < K; ++b)
    {
        const auto put = [base] (float before, float from, float to, float lowest) {
            const float more = to - from;
            return more > 0.0f ? std::max (before, lowest + base) + more : before + more;
        };
        out.harmonic[b] = voiced ? put (came.harmonic[b], x[b], y[b], kFloor) : came.harmonic[b];
        out.noise[b] = put (came.noise[b], x[b + K], y[b + K], kNoiseFloor);
    }
    const float changed = loudnessOf (out, f.f0) - (float) f.loudness;
    const bool loud = f.loudness > f.top - 20.0;
    lift += lifts.take (loud ? heard : 0.0f, keep) * (std::clamp (changed, -30.0f, 30.0f) - lift);
    const float back = lift * lifts.weight / (lifts.weight + 5.0f);
    for (std::size_t b = 0; b < K; ++b)
    {
        out.harmonic[b] -= voiced ? back : 0.0f;
        out.noise[b] -= back;
    }
    const float now = 0.02f * heard;
    for (std::size_t i = 0; i < y.size(); ++i)
        if (i >= K || voiced)
            shown[i] += now * (y[i] - x[i] - back - shown[i]);
}

void Restorer::enhance (const Frame& f, float heard, double amount, Curve& y) noexcept
{
    static const float slow = keepFor (8.0), calm = keepFor (1.5), fall = keepFor (0.05);
    const auto share = (float) amount;
    if (std::abs (f.logPitch - knownPitch) > 0.02 || f.singing != knownSinging)
    {
        knownPitch = f.logPitch;
        knownSinging = f.singing;
        studio = studioColour (knownPitch, knownSinging);
    }
    // The colour of the recording, learnt from vowels and from consonants.
    const std::size_t kind = f.f0 > 0.0 ? 0 : 1, table = kind == 0 ? 0 : 2;
    const float* now = kind == 0 ? y.data() : y.data() + K;
    const float in = seen[kind].take (heard, slow);
    for (std::size_t b = 0; b < K; ++b)
        colour.mean[kind][b] += in * (now[b] - colour.mean[kind][b]);
    colour.weight[kind] = seen[kind].weight;
    if (amount <= 0.0)
        return; // the colour is learnt all the same: a session keeps it
    const auto& all_ = f.colour != nullptr && f.colour->known() ? *f.colour : colour;
    Bands raw, sure;
    float offset = 0.0f, all = 1.0e-6f; // a level is no colour
    for (std::size_t b = 0; b < K; ++b)
    {
        float sum = 0.0f, precision = 1.0e-6f;
        for (const std::size_t k : { std::size_t { 0 }, std::size_t { 1 } })
        {
            const std::size_t t = k == 0 ? 0 : 2;
            const float alive_ = std::clamp ((all_.mean[k][b] - (k == 0 ? kFloor : kNoiseFloor) - 6.0f) / 10.0f, 0.0f, 1.0f); // nothing is raised that is not there
            const float p = alive_ * all_.weight[k] / (all_.weight[k] + 40.0f) / (studio.spread[t][b] * studio.spread[t][b]);
            sum += p * (studio.mean[t][b] - all_.mean[k][b]);
            precision += p;
        }
        raw[b] = sum / precision;
        sure[b] = precision;
        offset += sum;
        all += precision;
    }
    for (std::size_t b = 0; b < K; ++b)
    {
        // Good recordings of different people differ as well: only what goes beyond that is a fault of this one.
        const float d = raw[b] - offset / all, usual = 0.7f / std::sqrt (sure[b]);
        raw[b] = sure[b] > 1.0e-4f ? std::copysign (std::max (0.0f, std::abs (d) - usual), d) : 0.0f;
    }
    for (int b = 0; b < kBands; ++b)
    {
        float s = 0.0f, w = 0.0f;
        for (int j = std::max (0, b - 3); j <= std::min (kBands - 1, b + 3); ++j)
        {
            const float v = 4.0f - (float) std::abs (j - b);
            s += v * raw[(std::size_t) j];
            w += v;
        }
        curve[(std::size_t) b] = std::clamp (s / w, -9.0f, 9.0f);
    }
    // Loud and soft come a little nearer to each other.
    const auto l = (float) f.loudness;
    level += levels.take (heard, calm) * (l - level);
    const float closer = levels.weight > 1.0f ? -0.35f * share * heard * std::clamp (l - level, -12.0f, 12.0f) : 0.0f;
    for (std::size_t b = 0; b < K; ++b)
    {
        // Single bands that jump out further than 95 % of all frames of a studio do are held back.
        const float most = studio.mean[table][b] + studio.most[table][b];
        const float jump = std::max (0.0f, now[b] + share * curve[b] - most);
        over[b] = std::max (jump, fall * over[b]);
        const float gain = share * (curve[b] - 0.6f * over[b]) + closer;
        y[b] += gain;
        y[b + K] += gain;
    }
}
} // namespace zygote::voice
