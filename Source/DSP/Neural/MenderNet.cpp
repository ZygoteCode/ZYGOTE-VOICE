#include "DSP/Neural/MenderNet.h"

#include "DSP/Identity/Performance.h"
#include "DSP/Neural/ListenerNet.h"

#include <algorithm>
#include <cmath>

namespace zygote::voice
{
std::shared_ptr<const MenderNet> MenderNet::read (const void* data, std::size_t size, std::string& error, bool exact)
{
    auto n = std::make_shared<MenderNet>();
    return n->load (data, size, "mender", kInput, kOutput, error, exact) ? n : nullptr;
}

double MenderNet::base (double loudness, double top) noexcept { return std::max (loudness, top - 60.0); }

void DamagePicture::reset() noexcept
{
    sum.fill (0.0f);
    square.fill (0.0f);
    weight.fill (0.0f);
}

void DamagePicture::see (const Envelope& e, const std::array<float, (std::size_t) kBands>& plain, double f0, double voicing, double loudness, double top, float* out) noexcept
{
    static_assert (MenderNet::kSeen == ListenerNet::kInput);
    ListenerNet::see (e, plain, f0, voicing, MenderNet::base (loudness, top), top, out);
    static const float keep = (float) std::exp (-kFrameSeconds / 3.0);
    constexpr auto K = (std::size_t) kBands;
    const float loud = 1.0f / (1.0f + std::exp (-(out[3 * K + 3] * 12.0f + 30.0f) / 3.0f));
    const float now[2] { loud * out[3 * K], loud };
    float* mean = out + MenderNet::kSeen;
    float* spread = mean + kEnvelope;
    for (std::size_t part = 0; part < 2; ++part)
    {
        weight[part] = keep * weight[part] + now[part];
        const float n = 1.0f / (weight[part] + 1.0e-3f);
        for (std::size_t b = part * K; b < (part + 1) * K; ++b)
        {
            const float x = out[b];
            sum[b] = keep * sum[b] + now[part] * x;
            square[b] = keep * square[b] + now[part] * x * x;
            mean[b] = sum[b] * n;
            spread[b] = std::sqrt (std::max (square[b] * n - mean[b] * mean[b], 0.0f) + 1.0e-4f);
        }
    }
}
} // namespace zygote::voice
