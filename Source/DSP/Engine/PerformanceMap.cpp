#include "DSP/Engine/PerformanceMap.h"

#include <algorithm>
#include <cmath>

namespace zygote::voice
{
MapSettings mapSettings (const ParamSet& p, bool singing) noexcept
{
    MapSettings s;
    s.similarity = p.unit (Param::Similarity);
    s.timbre = p.unit (Param::Timbre);
    s.stability = p.unit (Param::Stability);
    s.formant = p.get (Param::Formant);
    s.transpose = p.get (Param::Transpose);
    s.pitchDetail = p.unit (Param::PitchDetail);
    s.prosody = p.unit (Param::Prosody);
    s.vibrato = p.unit (Param::Vibrato);
    s.emotion = p.unit (Param::Emotion);
    s.expression = p.unit (Param::Expression);
    s.articulation = p.unit (Param::Articulation);
    s.breath = p.unit (Param::Breath);
    s.registers = p.unit (Param::Register);
    s.pitchMode = (PitchMode) p.choice (Param::PitchMode);
    s.melodyLock = p.on (Param::MelodyLock);
    s.singing = singing;
    return s;
}

double transposition (const MapSettings& s, const VoiceNormal& source, const VoiceNormal& target, const double* current) noexcept
{
    double octaves = 0.0;
    if (s.pitchMode != PitchMode::AsPerformed)
    {
        octaves = std::clamp (target.mu - source.mu, -2.0, 2.0);
        if (s.pitchMode == PitchMode::MatchOctave || (s.singing && s.melodyLock))
        {
            const double at = current != nullptr ? *current - s.transpose / 12.0 : 0.5;
            octaves = std::abs (at - std::round (at)) < 1.0e-6 && std::abs (octaves - at) < 0.65 ? std::round (at) : std::round (octaves);
        }
    }
    return octaves + s.transpose / 12.0;
}

namespace
{
double rangeOf (const MapSettings& s, const VoiceNormal& source, const VoiceNormal& target) noexcept
{
    return s.singing ? 1.0 : s.prosody + (1.0 - s.prosody) * std::clamp (target.sd / source.sd, 0.4, 2.5);
}
} // namespace

bool PitchMap::untouched (const MapSettings& s, const VoiceNormal& source, const VoiceNormal& target) noexcept
{
    return s.vibrato == 1.0 && s.pitchDetail == 1.0 && rangeOf (s, source, target) == 1.0;
}

double PitchMap::map (const double* x, int middle, int count, const MapSettings& s, const VoiceNormal& source, const VoiceNormal& target, double octaves) noexcept
{
    const double here = x[middle];
    if (here <= 0.0)
        return 0.0;
    const double range = rangeOf (s, source, target);
    if (untouched (s, source, target))
        return here + octaves;
    // Means over the voiced neighbours of the same run: 360 ms for the line, 35 ms for what lies above a vibrato.
    const auto smooth = [&] (int reach) {
        double sum = 1.0 * here, weight = 1.0;
        for (const int side : { -1, 1 })
            for (int d = 1; d <= reach; ++d)
            {
                const int i = middle + side * d;
                if (i < 0 || i >= count || x[i] <= 0.0 || std::abs (x[i] - x[i - side]) > 0.25)
                    break;
                const double w = 0.5 + 0.5 * std::cos (3.14159265358979 * d / (reach + 1));
                sum += w * x[i];
                weight += w;
            }
        return sum / weight;
    };
    const double line = smooth (kReach), quick = smooth (1);
    const double moved = source.mu + (line - source.mu) * range;
    return moved + s.vibrato * (quick - line) + s.pitchDetail * (here - quick) + octaves;
}

void weighPerformance (std::array<float, (std::size_t) kPerformance>& p, double soundingLog, const MapSettings& s, const VoiceNormal& target) noexcept
{
    if (p[0] > 0.5f)
    {
        const double own = std::clamp ((soundingLog - target.mu) / target.sd, -3.5, 3.5);
        p[1] = (float) (s.registers * p[1] + (1.0 - s.registers) * own);
    }
    const auto e = (float) s.emotion;
    p[5] = std::clamp (p[5] * e, -1.5f, 1.5f);
    p[6] = std::clamp (p[6] * e, -1.5f, 1.5f);
}

namespace
{
constexpr float kMost = 90.0f; // what the recording does not have is made anew (DirectSynth): it may be asked for
}

float EnvelopeMap::drift() const noexcept
{
    double sum = 0.0;
    for (const float v : missing)
        sum += (double) v * v;
    return (float) std::sqrt (sum / (double) missing.size());
}

void EnvelopeMap::reset() noexcept
{
    mean.fill (0.0f);
    slowSource.fill (0.0f);
    slowTarget.fill (0.0f);
    held.fill (0.0f);
    missing.fill (0.0f);
    gone = whole = 0.0;
    level = 0.0;
    seenVoiced = seenAny = 0;
    started = wasVoiced = false;
}

void EnvelopeMap::map (const Envelope& source, double loudness, double top, bool voiced, const std::array<float, (std::size_t) kEnvelope>& answer, float confidence, double sounding, const MapSettings& s, Envelope& out) noexcept
{
    constexpr auto K = (std::size_t) kBands;
    static const auto keep = [] (double seconds) { return (float) std::exp (-kFrameSeconds / seconds); };
    const auto heard = audibilityOf (loudness, top, voiced);
    const float audible = heard.noise;

    // Expression: the loudness around its running mean.
    if (! started)
        level = loudness;
    if (audible > 0.5f)
        level += (1.0 - keep (1.5)) * (loudness - level);
    const double loud = loudness + audible * std::clamp ((s.expression - 1.0) * (loudness - level), -18.0, 12.0);

    // Formant trim: the answer is read a little lower or higher on the frequency axis.
    Curve target;
    if (std::abs (s.formant) < 1.0e-6)
        target = answer;
    else
        for (std::size_t b = 0; b < K; ++b)
        {
            const double p = BandAxis::position (bandAxis().centre[b] * std::exp2 (-s.formant / 12.0));
            const auto i = (std::size_t) std::min ((int) p, kBands - 2);
            const auto x = (float) (p - (double) i);
            target[b] = answer[i] + x * (answer[i + 1] - answer[i]);
            target[b + K] = answer[i + K] + x * (answer[i + 1 + K] - answer[i + K]);
        }

    // Without the floors that the networks know: what is quieter than they can say must not become louder.
    Curve own;
    for (std::size_t b = 0; b < K; ++b)
    {
        own[b] = source.harmonic[b] - (float) loudness;
        own[b + K] = source.noise[b] - (float) loudness;
    }

    // Articulation: the quick movement of the source in place of that of the target. Partials have a movement only while there are any:
    // their memory begins anew with every onset.
    const float slow = started ? keep (0.07) : 0.0f, slowVoiced = started && wasVoiced ? slow : 0.0f;
    Curve d;
    for (std::size_t b = 0; b < d.size(); ++b)
    {
        if (b < K && ! voiced)
        {
            d[b] = target[b] - own[b];
            continue;
        }
        const float k = b < K ? slowVoiced : slow, bottom = b < K ? kFloor : kNoiseFloor;
        const float moving = std::max (own[b], bottom); // both movements above the same floor
        slowSource[b] = moving + k * (slowSource[b] - moving);
        slowTarget[b] = target[b] + k * (slowTarget[b] - target[b]);
        const float quick = target[b] - slowTarget[b];
        d[b] = target[b] - own[b] + (float) s.articulation * ((moving - slowSource[b]) - quick);
        if (d[b] > 0.0f && target[b] < bottom + 1.0f)
            d[b] = 0.0f; // "nothing" is no wish for more
    }
    // Timbre: only the mean colour of the difference, or all that the voice does with every sound.
    if (audible > 0.5f)
    {
        ++seenAny;
        const float a = std::max (1.0f - keep (3.0), 1.0f / (float) std::min (seenAny, 1 << 20));
        for (std::size_t b = K; b < d.size(); ++b)
            mean[b] += a * (std::clamp (d[b], -40.0f, 40.0f) - mean[b]);
        if (voiced)
        {
            ++seenVoiced;
            const float v = std::max (1.0f - keep (3.0), 1.0f / (float) std::min (seenVoiced, 1 << 20));
            for (std::size_t b = 0; b < K; ++b)
                mean[b] += v * (std::clamp (d[b], -40.0f, 40.0f) - mean[b]);
        }
    }
    const auto t = (float) s.timbre;
    for (std::size_t b = 0; b < d.size(); ++b)
        d[b] = mean[b] + t * (d[b] - mean[b]);

    // Consistency: the difference of two voices moves more slowly than the voices do. The less the reference says about a sound,
    // the calmer it is kept. A change between voiced and unvoiced is not held up.
    const double calm = 0.07 * s.stability * (1.3 - 0.8 * confidence);
    const float hold = started && voiced == wasVoiced && calm > 1.0e-4 ? keep (calm) : 0.0f;
    for (std::size_t b = 0; b < d.size(); ++b)
        d[b] = held[b] = d[b] + hold * (held[b] - d[b]);

    // Breaths, sighs and whispers may stay the performer's: unvoiced and well under the loud syllables.
    const double quiet = voiced ? 0.0 : std::clamp ((top - 8.0 - loudness) / 14.0, 0.0, 1.0);
    const auto stay = (float) (1.0 - s.breath * quiet);
    const auto similarity = (float) s.similarity;
    for (std::size_t b = 0; b < K; ++b)
    {
        // Where nothing is said nothing is changed: the noise of a pause has no speaker.
        out.harmonic[b] = own[b] + similarity * std::clamp (d[b], -45.0f, kMost);
        out.noise[b] = own[b + K] + similarity * audible * stay * std::clamp (d[b + K], -45.0f, kMost);
    }
    if (voiced && audible > 0.5f)
    {
        const float a = keep (2.0);
        double way = 0.0, all = 0.0;
        for (std::size_t b = 0; b < K; ++b)
        {
            const float wanted = std::clamp (target[b] - own[b], -45.0f, kMost), done = out.harmonic[b] - own[b];
            way += (double) done * wanted;
            all += (double) wanted * wanted;
            missing[b] = (wanted - done) + a * (missing[b] - (wanted - done));
        }
        gone = way + (double) a * (gone - way);
        whole = all + (double) a * (whole - all);
    }
    // At the loudness of the performance, whatever the envelope has become.
    if (similarity > 0.0f || std::abs (s.expression - 1.0) > 1.0e-9)
    {
        const auto shift = (float) (loud - loudnessOf (out, voiced ? sounding : 0.0));
        const float w = std::min (1.0f, similarity * 4.0f);
        const auto plain = (float) loud;
        for (std::size_t b = 0; b < K; ++b)
        {
            out.harmonic[b] += plain + w * (shift - plain);
            out.noise[b] += plain + w * (shift - plain);
        }
    }
    else
        for (std::size_t b = 0; b < K; ++b)
        {
            out.harmonic[b] = source.harmonic[b];
            out.noise[b] = source.noise[b];
        }
    started = true;
    wasVoiced = voiced;
}
} // namespace zygote::voice
