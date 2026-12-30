#pragma once

#include "DSP/Core/Fft.h"

#include <cstdint>
#include <memory>
#include <vector>

struct WebRtcVadInst;

namespace zygote::large
{
/** Whether anybody speaks or sings, as Applio finds it out: the detector of WebRTC (ThirdParty/webrtc_vad) at its strictest, and beside it an ear for held notes, which that one takes for a machine. 16 kHz. */
class Vad
{
public:
    /** strict: 0 .. 3, how sure it has to be. */
    explicit Vad (int strict = 3);
    ~Vad();
    void reset();
    /** The next n samples, any number of them. True if there is a voice in any part of them. */
    [[nodiscard]] bool isSpeech (const float* x, int n);

private:
    static constexpr int kFrame = 480; // 30 ms
    [[nodiscard]] bool isHeldNote (const std::int16_t* x);
    struct Free
    {
        void operator() (WebRtcVadInst* v) const noexcept;
    };
    std::unique_ptr<WebRtcVadInst, Free> detector;
    int mode;
    voice::RealFft fft;
    std::vector<float> window, piece, re, im;
    std::vector<std::int16_t> waiting; // samples that do not fill a frame yet
    double room = 0.0001;
    bool last = false; // whether there was a voice in the last whole frames
};
} // namespace zygote::large
