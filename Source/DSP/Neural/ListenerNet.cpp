#include "DSP/Neural/ListenerNet.h"

#include "DSP/Identity/Performance.h"

#include <algorithm>
#include <cmath>

namespace zygote::voice
{
std::shared_ptr<const ListenerNet> ListenerNet::read (const void* data, std::size_t size, std::string& error, bool exact)
{
    auto n = std::make_shared<ListenerNet>();
    return n->load (data, size, "listener", kInput, kContent, error, exact) ? n : nullptr;
}

void ListenerNet::see (const Envelope& e, const std::array<float, (std::size_t) kBands>& plain, double f0, double voicing, double loudness, double top, float* out) noexcept
{
    const auto l = (float) loudness;
    const float v = f0 > 0.0 ? 1.0f : 0.0f;
    for (std::size_t b = 0; b < plain.size(); ++b)
    {
        out[b] = (std::max (e.harmonic[b] - l, kFloor) + 35.0f) / 20.0f * v;
        out[b + (std::size_t) kBands] = (std::max (e.noise[b] - l, kNoiseFloor) + 60.0f) / 18.0f;
        out[b + (std::size_t) (2 * kBands)] = (std::max (plain[b] - l, kNoiseFloor) + 60.0f) / 18.0f;
    }
    constexpr auto k = (std::size_t) (3 * kBands);
    out[k] = v;
    out[k + 1] = v * (float) std::log2 (std::max (f0, 50.0) / 200.0);
    out[k + 2] = (float) voicing;
    out[k + 3] = (float) std::clamp ((loudness - top) / 12.0, -6.0, 1.5);
}

std::vector<std::array<float, (std::size_t) kContent>> listen (std::shared_ptr<const ListenerNet> net, const Track& track, double top)
{
    const int frames = track.frames();
    std::vector<std::array<float, (std::size_t) kContent>> out ((std::size_t) frames);
    FrameStream s;
    s.prepare (net);
    std::array<float, (std::size_t) ListenerNet::kInput> in {};
    std::array<float, (std::size_t) kContent> c {};
    for (int t = 0; t < frames + net->lookahead; ++t)
    {
        const auto i = (std::size_t) t;
        if (t < frames)
            ListenerNet::see (track.envelope[i], track.plain[i], track.f0[i], track.voicing[i], track.loudness[i], top, in.data());
        const int at = s.push (t < frames ? in.data() : nullptr, c.data());
        if (at >= 0 && at < frames)
            out[(std::size_t) at] = c;
    }
    return out;
}
} // namespace zygote::voice
