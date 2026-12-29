#pragma once

#include "UI/SignalFeed.h"
#include "UI/Theme.h"

namespace zygote::ui
{
/** Level of input or output: RMS bar, peak line, scale in dBFS. */
class LevelMeter final : public juce::Component, public juce::SettableTooltipClient
{
public:
    explicit LevelMeter (const juce::String& name) : title (name) { setTooltip (name + " level: bar RMS, line peak, dBFS."); }
    void push (float rmsDb, float peakLinear);
    void paint (juce::Graphics&) override;

private:
    juce::String title;
    float level = -120.0f, peak = -120.0f;
};

/** The mean spectrum of what came in and of what goes out, over the last seconds that were not silent, from the loudest band down to 55 dB under it. */
void paintMeanSpectra (juce::Graphics&, juce::Rectangle<float>, const SignalFeed&, juce::Colour source, juce::Colour result, bool atWork);

/** Waveform and pitch of source and result over time, and the envelopes of the sound at hand; with the natural engine, which knows no envelopes, the mean spectra. */
class PerformanceView final : public juce::Component, public juce::SettableTooltipClient
{
public:
    explicit PerformanceView (const SignalFeed& f);
    void paint (juce::Graphics&) override;
    void setNatural (bool n);

private:
    void paintWave (juce::Graphics&, juce::Rectangle<float>);
    void paintPitch (juce::Graphics&, juce::Rectangle<float>);
    void paintEnvelopes (juce::Graphics&, juce::Rectangle<float>);
    const SignalFeed& feed;
    bool natural = false;
};

/** Spectrogram of source, result or the difference. */
class SpectrogramView final : public juce::Component
{
public:
    explicit SpectrogramView (const SignalFeed& f);
    void resized() override;
    void paint (juce::Graphics&) override;
    /** Draws the columns that have arrived since the last call. */
    void refresh();
    void setSource (int s);

private:
    const SignalFeed& feed;
    juce::Image image { juce::Image::RGB, SignalFeed::kColumns, SignalFeed::kRows, true, juce::SoftwareImageType() }; // scrolled pixel by pixel
    int drawn = 0, source = 1;
    std::array<juce::TextButton, 3> buttons;
};
} // namespace zygote::ui
