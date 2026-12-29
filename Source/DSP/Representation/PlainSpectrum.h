#pragma once

#include "DSP/Representation/Bands.h"

namespace zygote::voice
{
/** The third spectrum of the analyser (RepAnalyzer::plain) worked out from the other two: power per hertz in dB, as a fixed window of 1024 samples
    at 44.1 kHz sees partials of these levels and this breath (ML/zvista/disguise.py, plain_of). For envelopes that nobody has sung: restored ones. */
void plainOf (const Envelope& e, double f0, std::array<float, (std::size_t) kBands>& out) noexcept;
} // namespace zygote::voice
