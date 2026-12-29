#include "DSP/Synthesis/NoiseShaper.h"

namespace zygote::voice
{
void NoiseShaper::prepare (double sampleRate, bool quick)
{
    length = transformSize (sampleRate) / (quick ? 2 : 1);
    fft.prepare (length);
    const auto n = (std::size_t) length;
    buffer.assign (n, 0.0f);
    analysis.resize (n);
    synthesis.resize (n);
    for (int i = 0; i < length; ++i)
    {
        analysis[(std::size_t) i] = (float) std::sqrt (0.5 - 0.5 * std::cos (kTwoPi * (i + 0.5) / length));
        synthesis[(std::size_t) i] = analysis[(std::size_t) i] * 0.5f; // four Hann windows add up to two
    }
    re.assign (n / 2 + 1, 0.0f);
    im.assign (n / 2 + 1, 0.0f);
    lower.resize (n / 2 + 1);
    upper.resize (n / 2 + 1);
    for (int k = 0; k <= length / 2; ++k)
    {
        const double p = BandAxis::position (k * sampleRate / length);
        lower[(std::size_t) k] = std::min ((int) p, kBands - 2);
        upper[(std::size_t) k] = (float) (p - lower[(std::size_t) k]);
    }
}

void NoiseShaper::window (const float* in, const Gains& gains, float* out) noexcept
{
    for (int i = 0; i < length; ++i)
        buffer[(std::size_t) i] = in[i] * analysis[(std::size_t) i];
    fft.forward (buffer.data(), re.data(), im.data());
    std::array<float, (std::size_t) kBands> linear;
    for (std::size_t b = 0; b < linear.size(); ++b)
        linear[b] = std::exp (0.115129254649702f * std::clamp (gains[b], -90.0f, 40.0f));
    for (std::size_t k = 0; k < re.size(); ++k)
    {
        const auto b = (std::size_t) lower[k];
        const float g = linear[b] + upper[k] * (linear[b + 1] - linear[b]);
        re[k] *= g;
        im[k] *= g;
    }
    fft.inverse (re.data(), im.data(), buffer.data());
    for (int i = 0; i < length; ++i)
        out[i] += buffer[(std::size_t) i] * synthesis[(std::size_t) i];
}
} // namespace zygote::voice
