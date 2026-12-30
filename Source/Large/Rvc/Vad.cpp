#include "Large/Rvc/Vad.h"

#include <algorithm>
#include <cmath>
#include <numbers>

extern "C"
{
#include "webrtc/common_audio/vad/include/webrtc_vad.h"
}

namespace zygote::large
{
void Vad::Free::operator() (WebRtcVadInst* v) const noexcept { WebRtcVad_Free (v); }

Vad::Vad (int strict) : detector (WebRtcVad_Create()), mode (std::clamp (strict, 0, 3))
{
    fft.prepare (1024); // the first power of two that holds a frame twice
    window.resize ((std::size_t) kFrame);
    for (int i = 0; i < kFrame; ++i)
        window[(std::size_t) i] = (float) (0.5 - 0.5 * std::cos (2.0 * std::numbers::pi * i / (kFrame - 1)));
    piece.resize ((std::size_t) fft.size());
    re.resize ((std::size_t) fft.numBins());
    im.resize ((std::size_t) fft.numBins());
    reset();
}
Vad::~Vad() = default;

void Vad::reset()
{
    (void) WebRtcVad_Init (detector.get());
    (void) WebRtcVad_set_mode (detector.get(), mode);
    waiting.clear();
    room = 0.0001;
    last = false;
}

/** Periodic, between 70 and 4000 Hz, and well above the room. */
bool Vad::isHeldNote (const std::int16_t* x)
{
    double mean = 0.0;
    for (int i = 0; i < kFrame; ++i)
        mean += x[i] / 32767.0;
    mean /= kFrame;
    std::vector<double> y ((std::size_t) kFrame), sum (1, 0.0);
    for (int i = 0; i < kFrame; ++i)
    {
        const double v = x[i] / 32767.0 - mean;
        y[(std::size_t) i] = v;
        sum.push_back (sum.back() + v * v);
    }
    if (std::sqrt (sum.back() / kFrame) < std::max (0.001, 3.0 * room))
        return false;
    std::fill (piece.begin(), piece.end(), 0.0f);
    for (std::size_t i = 0; i < y.size(); ++i)
        piece[i] = (float) y[i] * window[i];
    fft.forward (piece.data(), re.data(), im.data());
    double voice = 0.0, all = 0.0;
    for (std::size_t k = 0; k < re.size(); ++k)
    {
        const double e = (double) re[k] * re[k] + (double) im[k] * im[k], hz = (double) k * 16000.0 / fft.size();
        all += e;
        voice += hz >= 70.0 && hz <= 4000.0 ? e : 0.0;
    }
    if (voice < 0.75 * all)
        return false;
    std::fill (piece.begin(), piece.end(), 0.0f);
    std::transform (y.begin(), y.end(), piece.begin(), [] (double v) { return (float) v; });
    fft.forward (piece.data(), re.data(), im.data());
    for (std::size_t k = 0; k < re.size(); ++k)
    {
        re[k] = re[k] * re[k] + im[k] * im[k];
        im[k] = 0.0f;
    }
    fft.inverse (re.data(), im.data(), piece.data());
    double best = 0.0;
    for (int lag = 16000 / 1100; lag < std::min (kFrame - 1, 16000 / 70); ++lag)
    {
        const double both = std::sqrt (sum[(std::size_t) (kFrame - lag)] * (sum.back() - sum[(std::size_t) lag]));
        best = std::max (best, piece[(std::size_t) lag] / std::max (both, 1.0e-12));
    }
    return best >= 0.8;
}

bool Vad::isSpeech (const float* x, int n)
{
    double power = 0.0;
    for (int i = 0; i < n; ++i)
    {
        waiting.push_back ((std::int16_t) (std::clamp (x[i], -1.0f, 1.0f) * 32767.0f));
        power += (double) x[i] * x[i];
    }
    // Whole frames go through; what is left is heard once with silence behind it, so that nothing is noticed later than it could be, and once more when it is whole. As long as no frame is whole the last answer holds.
    const bool whole = waiting.size() >= (std::size_t) kFrame;
    bool found = false;
    std::size_t at = 0;
    const auto ask = [this] (const std::int16_t* f) { return WebRtcVad_Process (detector.get(), 16000, f, (std::size_t) kFrame) == 1 || isHeldNote (f); };
    for (; at + (std::size_t) kFrame <= waiting.size(); at += (std::size_t) kFrame)
        found = ask (waiting.data() + at) || found;
    waiting.erase (waiting.begin(), waiting.begin() + (std::ptrdiff_t) at);
    if (whole)
        last = found;
    found = found || last;
    if (! found && waiting.size() >= (std::size_t) kFrame / 3)
    {
        auto frame = waiting;
        frame.resize ((std::size_t) kFrame, 0);
        found = isHeldNote (frame.data());
    }
    if (! found && whole)
        room = 0.95 * room + 0.05 * std::min (std::sqrt (power / n), 0.01);
    return found;
}
} // namespace zygote::large
