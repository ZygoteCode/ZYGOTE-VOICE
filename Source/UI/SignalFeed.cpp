#include "UI/SignalFeed.h"

namespace zygote::ui
{
SignalFeed::SignalFeed()
{
    columns.resize ((std::size_t) kColumns);
    for (auto& c : columns)
    {
        c.inDb.fill (-120.0f);
        c.outDb.fill (-120.0f);
    }
    fft.prepare (kSize);
    window.resize ((std::size_t) kSize);
    float sum = 0.0f;
    for (int i = 0; i < kSize; ++i)
    {
        window[(std::size_t) i] = 0.5f - 0.5f * std::cos (2.0f * juce::MathConstants<float>::pi * ((float) i + 0.5f) / (float) kSize);
        sum += window[(std::size_t) i];
    }
    for (auto& w : window)
        w *= 2.0f / sum; // a full-scale sine reads 0 dB
    for (auto* v : { &scratch, &inRing, &outRing })
        v->assign ((std::size_t) kSize, 0.0f);
    for (auto* v : { &re, &im, &inPower, &outPower })
        v->assign ((std::size_t) kSize / 2 + 1, 0.0f);
    readIn.resize (8192);
    readOut.resize (8192);
    delay.assign (1 << 19, 0.0f); // the natural engine comes a second late at the worst, at any sampling rate
}

void SignalFeed::transform (const std::vector<float>& ring, std::vector<float>& power)
{
    for (int i = 0; i < kSize; ++i)
        scratch[(std::size_t) i] = ring[(std::size_t) ((ringPos + i) & (kSize - 1))] * window[(std::size_t) i];
    fft.forward (scratch.data(), re.data(), im.data());
    for (std::size_t k = 0; k < power.size(); ++k)
        power[k] = re[k] * re[k] + im[k] * im[k];
}

void SignalFeed::addColumn()
{
    transform (inRing, inPower);
    transform (outRing, outPower);
    const auto read = [this] (const std::vector<float>& power, double from, double to) {
        // Largest bin in the range, interpolated where the range is narrower than a bin.
        const double a = from * kSize / rate, b = to * kSize / rate;
        const int first = (int) std::ceil (a), last = (int) std::floor (b), top = kSize / 2;
        if (first > last)
        {
            const int k = juce::jlimit (0, top - 1, (int) a);
            const float t = (float) (a - k);
            return power[(std::size_t) k] * (1.0f - t) + power[(std::size_t) k + 1] * t;
        }
        float m = 0.0f;
        for (int k = juce::jmin (first, top); k <= juce::jmin (last, top); ++k)
            m = juce::jmax (m, power[(std::size_t) k]);
        return m;
    };
    const auto db = [] (float p) { return 10.0f * std::log10 (p + 1.0e-12f); };
    for (int r = 0; r < kRows; ++r)
    {
        const double lo = rowHz (r - 0.5), hi = rowHz (r + 0.5);
        current.inDb[(std::size_t) r] = db (read (inPower, lo, hi));
        current.outDb[(std::size_t) r] = db (read (outPower, lo, hi));
    }
    newest = (newest + 1) % kColumns;
    columns[(std::size_t) newest] = current;
    current = {};
    ++written;
}

bool SignalFeed::pull (ZygoteVoiceProcessor& p)
{
    while (p.readTelemetry (tele)) {}
    const double fs = p.getEngineSampleRate();
    if (fs > 0.0 && std::abs (fs - rate) > 0.5)
    {
        rate = fs;
        fill = 0;
    }
    columnLength = juce::jmax (64, juce::roundToInt (kSeconds * rate / kColumns));
    latency = juce::jlimit (0, (int) delay.size() - 1, tele.latency);

    bool added = false;
    for (int guard = 0; guard < 16; ++guard)
    {
        const int n = p.readAudio (readIn.data(), readOut.data(), (int) readIn.size());
        if (n <= 0)
            break;
        for (int i = 0; i < n; ++i)
        {
            // The input waits until the output has caught up.
            delay[(std::size_t) delayPos] = readIn[(std::size_t) i];
            const float in = delay[(std::size_t) ((delayPos - latency + (int) delay.size()) % (int) delay.size())], out = readOut[(std::size_t) i];
            delayPos = (delayPos + 1) % (int) delay.size();
            inRing[(std::size_t) ringPos] = in;
            outRing[(std::size_t) ringPos] = out;
            ringPos = (ringPos + 1) & (kSize - 1);
            current.inLow = juce::jmin (current.inLow, in);
            current.inHigh = juce::jmax (current.inHigh, in);
            current.outLow = juce::jmin (current.outLow, out);
            current.outHigh = juce::jmax (current.outHigh, out);
            if (++fill >= columnLength)
            {
                fill = 0;
                addColumn();
                added = true;
            }
        }
    }
    if (tele.frame.frame != lastFrame && tele.frame.frame >= 0)
    {
        lastFrame = tele.frame.frame;
        track.push_back ({ (double) written + (double) fill / columnLength, (float) tele.frame.sourceF0, (float) tele.frame.targetF0, tele.frame.confidence });
    }
    while (! track.empty() && track.front().column < written - kColumns)
        track.pop_front();
    return added;
}
} // namespace zygote::ui
