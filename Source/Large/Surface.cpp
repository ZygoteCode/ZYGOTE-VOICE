#include "Large/Surface.h"

#include "Large/LargeEngine.h"

#include <algorithm>

namespace zygote::large
{
std::vector<float> surfaceOf (const std::vector<float>& x, double sampleRate, const voice::Track& track)
{
    const auto frames = (std::size_t) track.frames();
    std::vector<voice::TargetFrame> own (frames);
    for (std::size_t t = 0; t < frames; ++t)
    {
        own[t].f0 = track.f0[t];
        own[t].slope = track.f0[t] > 0.0f ? track.f0[t] * 0.693147180559945 * track.slope[t] : 0.0;
        own[t].envelope = track.envelope[t];
    }
    auto y = resample (x, sampleRate, 44100.0);
    y.resize (frames * 512, 0.0f);
    const auto was = melForSound (y), made = melForSound (soundFrom (own));
    std::vector<float> out (frames * (std::size_t) voice::kSurface, 0.0f);
    for (std::size_t i = 0; i < std::min ({ out.size(), was.rows.size(), made.rows.size() }); ++i)
        out[i] = was.rows[i] - made.rows[i];
    return out;
}
} // namespace zygote::large
