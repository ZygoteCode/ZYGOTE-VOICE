#pragma once

#include <array>
#include <cstddef>

namespace zygote::voice
{
inline constexpr int kMaxPartials = 420; // 21 kHz at 50 Hz

/** The periodic part of one frame: complex amplitudes of the partials, turned back to the pitch phase of the whole phrase.
    Partial k sounds as Re (c_k exp (2 pi i k phase (t))). Amplitudes that stay put when the pitch moves are what makes a
    waveform keep its shape. */
struct PartialFrame
{
    double seconds = 0.0; // centre
    double f0 = 0.0;      // Hz, 0 = unvoiced
    double slope = 0.0;   // Hz per second
    double phase = 0.0;   // cycles since the phrase began
    int count = 0;
    std::array<float, (std::size_t) kMaxPartials + 1> re {}, im {}; // from 1
    void silence() noexcept
    {
        count = 0;
        re.fill (0.0f);
        im.fill (0.0f);
    }
};
} // namespace zygote::voice
