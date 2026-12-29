#pragma once

#include <array>

namespace zygote::voice
{
/** Frequency axis of every envelope: 80 bands, half an equivalent rectangular bandwidth apart (Glasberg & Moore 1990), from 60 Hz
    to 20 kHz: 39 Hz apart at 500 Hz, 174 Hz at 3 kHz. */
inline constexpr int kBands = 80;
inline constexpr double kLowestBand = 60.0, kHighestBand = 20000.0;
inline constexpr float kFloorDb = -120.0f;

struct BandAxis
{
    std::array<double, (std::size_t) kBands> centre {};
    std::array<double, (std::size_t) kBands + 1> edge {}; // geometric means of the centres; first 0
    BandAxis() noexcept;
    /** Position of a frequency on the axis in bands (0 = first centre), clamped to it. */
    [[nodiscard]] static double position (double hz) noexcept;
};
[[nodiscard]] const BandAxis& bandAxis() noexcept;

/** What one frame of a voice looks like without its pitch.
    harmonic: level of a partial at the band centre, dB re. a full-scale sine (floor when unvoiced).
    noise: power per hertz between the partials, dB re. full scale. */
struct Envelope
{
    std::array<float, (std::size_t) kBands> harmonic {}, noise {};
    void clear() noexcept
    {
        harmonic.fill (kFloorDb);
        noise.fill (kFloorDb - 40.0f);
    }
};
} // namespace zygote::voice
