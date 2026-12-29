#pragma once

#include "DSP/Representation/Partials.h"

namespace zygote::voice
{
/** Pitch phase between two frames: the integral of a cubic that meets pitch and slope at both ends, plus the small
    correction that the measured phases ask for. */
struct PhasePath
{
    double start = 0.0, length = 1.0; // cycles, seconds
    double f0 = 0.0, d0 = 0.0, f1 = 0.0, d1 = 0.0, fix = 0.0;
    /** u from 0 to 1. */
    [[nodiscard]] double at (double u) const noexcept
    {
        const double u2 = u * u, u3 = u2 * u, u4 = u3 * u;
        const double p = f0 * (u - u3 + 0.5 * u4) + f1 * (u3 - 0.5 * u4) + length * (d0 * (0.5 * u2 - 2.0 / 3.0 * u3 + 0.25 * u4) + d1 * (0.25 * u4 - u3 / 3.0));
        return start + length * p + fix * u2 * (3.0 - 2.0 * u);
    }
};

/** Adds the partials between two frames to `out`. Amplitudes go in straight lines (complex), the phase follows the path.
    Every partial is worked out from the one below by the recursion of the sines: no table, no drift. */
void renderPartials (const PartialFrame& a, const PartialFrame& b, const PhasePath& path, float* out, int samples, double firstU, double stepU, double sampleRate) noexcept;

/** Follows the pitch phase from frame to frame and corrects it with the phases that were measured, so that the high partials
    keep in step too: an error of a fifth of a hertz would turn partial 100 by a quarter of a circle in one frame. */
class PhaseTracker
{
public:
    void reset() noexcept { last.silence(); last.f0 = last.phase = last.slope = last.seconds = 0.0; }
    /** now: amplitudes relative to the frame centre (RepAnalyzer). Sets phase, turns the amplitudes to it, returns the way there. */
    PhasePath advance (PartialFrame& now) noexcept;
    [[nodiscard]] const PartialFrame& previous() const noexcept { return last; }

private:
    PartialFrame last;
};
} // namespace zygote::voice
