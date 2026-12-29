#pragma once

#include "DSP/Core/Fft.h"
#include "PluginProcessor/PluginProcessor.h"

#include <array>
#include <deque>
#include <vector>

namespace zygote::ui
{
/** The last seconds of audio and pitch for the displays. The input is delayed by the latency, so it lines up with the output.
    Lives on the message thread; the audio arrives through the processor's lock-free queue. */
class SignalFeed
{
public:
    static constexpr int kColumns = 640, kRows = 128, kSize = 4096;
    static constexpr double kSeconds = 8.0;
    static constexpr double kLowHz = 20.0, kHighHz = 20000.0;

    struct Column
    {
        float inLow = 0, inHigh = 0, outLow = 0, outHigh = 0;
        std::array<float, (std::size_t) kRows> inDb {}, outDb {};
    };
    struct Pitch
    {
        double column = 0.0; // number of the column it belongs to
        float source = 0.0f, target = 0.0f, confidence = 0.0f;
    };

    SignalFeed();
    /** Takes what has arrived; true when a new column is ready. */
    bool pull (ZygoteVoiceProcessor& p);

    /** age 0 = newest. */
    [[nodiscard]] const Column& column (int age) const noexcept { return columns[(std::size_t) ((newest - age + 2 * kColumns) % kColumns)]; }
    [[nodiscard]] int columnsWritten() const noexcept { return written; }
    [[nodiscard]] const std::deque<Pitch>& pitches() const noexcept { return track; }
    [[nodiscard]] const voice::VoiceEngine::Telemetry& telemetry() const noexcept { return tele; }
    [[nodiscard]] double sampleRate() const noexcept { return rate; }
    [[nodiscard]] static double rowHz (double row) noexcept { return kLowHz * std::pow (kHighHz / kLowHz, row / (kRows - 1)); }

private:
    void addColumn();
    void transform (const std::vector<float>& ring, std::vector<float>& power);

    double rate = 48000.0;
    int columnLength = 600, fill = 0, newest = 0, written = 0, latency = 0;
    std::vector<Column> columns;
    std::deque<Pitch> track;
    std::int64_t lastFrame = -1;
    voice::VoiceEngine::Telemetry tele;
    voice::RealFft fft;
    std::vector<float> window, scratch, re, im, inPower, outPower, inRing, outRing, readIn, readOut, delay;
    int ringPos = 0, delayPos = 0;
    Column current;
};
} // namespace zygote::ui
