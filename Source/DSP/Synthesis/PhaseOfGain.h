#pragma once

#include "DSP/Core/Fft.h"
#include "DSP/Representation/Bands.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace zygote::voice
{
/** The phase that belongs to a change of level (docs/mathematics/representation.md, section 5).

    A resonance rings after the pulse, never before it. If only the levels of the partials are changed, the new resonances ring to
    both sides, and a low voice loses the bite of its pulses. A throat is a minimum phase system: its phase follows from its level
    by a Hilbert transform, worked out here through the cepstrum. No change of level gives no phase, to the last bit. */
class PhaseOfGain
{
public:
    void prepare (double sampleRate)
    {
        size = 2048;
        while (size * 48000.0 < 2048.0 * sampleRate * 0.75)
            size *= 2;
        fft.prepare (size);
        const auto bins = (std::size_t) (size / 2 + 1);
        step = sampleRate / size;
        lower.resize (bins);
        upper.resize (bins);
        for (std::size_t k = 0; k < bins; ++k)
        {
            const double p = BandAxis::position ((double) k * step);
            lower[k] = std::min ((int) p, kBands - 2);
            upper[k] = (float) (p - lower[k]);
        }
        level.assign (bins, 0.0f);
        phase.assign (bins, 0.0f);
        nothing.assign (bins, 0.0f);
        cepstrum.assign ((std::size_t) size, 0.0f);
        flat = true;
    }

    /** gains: change of level in dB on the band axis. */
    void set (const std::array<float, (std::size_t) kBands>& gains) noexcept
    {
        flat = std::all_of (gains.begin(), gains.end(), [] (float g) { return std::abs (g) < 1.0e-6f; });
        if (flat)
            return;
        std::array<float, (std::size_t) kBands> g;
        for (std::size_t b = 0; b < g.size(); ++b)
            g[b] = 0.115129254649702f * std::clamp (gains[b], -36.0f, 36.0f); // natural logarithm of the amplitude
        for (std::size_t k = 0; k < level.size(); ++k)
        {
            const auto b = (std::size_t) lower[k];
            level[k] = g[b] + upper[k] * (g[b + 1] - g[b]);
        }
        fft.inverse (level.data(), nothing.data(), cepstrum.data());
        cepstrum[0] = cepstrum[(std::size_t) size / 2] = 0.0f;
        for (std::size_t n = (std::size_t) size / 2 + 1; n < cepstrum.size(); ++n)
            cepstrum[n] = -cepstrum[n];
        fft.forward (cepstrum.data(), level.data(), phase.data());
    }

    /** Radians at a frequency. */
    [[nodiscard]] double at (double hz) const noexcept
    {
        if (flat)
            return 0.0;
        const double p = std::clamp (hz / step, 0.0, (double) phase.size() - 1.001);
        const auto k = (std::size_t) p;
        return phase[k] + (p - (double) k) * (phase[k + 1] - phase[k]);
    }

private:
    int size = 2048;
    double step = 1.0;
    bool flat = true;
    RealFft fft;
    std::vector<int> lower;
    std::vector<float> upper, level, phase, nothing, cepstrum;
};
} // namespace zygote::voice
