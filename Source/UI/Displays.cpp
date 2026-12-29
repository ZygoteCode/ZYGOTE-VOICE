#include "UI/Displays.h"

namespace zygote::ui
{
namespace
{
/** Dark blue, violet, orange, pale yellow: rising brightness, readable without colour vision. */
juce::Colour heat (float v)
{
    static const std::array<juce::Colour, 256> table = [] {
        const std::array<std::pair<float, juce::Colour>, 6> stops { { { 0.0f, juce::Colour (0xff101216) }, { 0.25f, juce::Colour (0xff1f2a5a) }, { 0.45f, juce::Colour (0xff6b3a8c) },
                                                                     { 0.65f, juce::Colour (0xffd0526a) }, { 0.82f, juce::Colour (0xfff5a24a) }, { 1.0f, juce::Colour (0xfffdf3c8) } } };
        std::array<juce::Colour, 256> t;
        for (int i = 0; i < 256; ++i)
        {
            const float x = (float) i / 255.0f;
            std::size_t k = 0;
            while (k + 2 < stops.size() && x > stops[k + 1].first)
                ++k;
            t[(std::size_t) i] = stops[k].second.interpolatedWith (stops[k + 1].second, juce::jlimit (0.0f, 1.0f, (x - stops[k].first) / (stops[k + 1].first - stops[k].first)));
        }
        return t;
    }();
    return table[(std::size_t) juce::jlimit (0, 255, juce::roundToInt (v * 255.0f))];
}

const juce::Colour kSourceColour { 0xff8d96a3 }, kTargetColour { 0xffad86f5 };

void frameOf (juce::Graphics& g, juce::Rectangle<float> r, const juce::String& title)
{
    g.setColour (colours::background.withAlpha (0.5f));
    g.fillRoundedRectangle (r, 4.0f);
    g.setColour (colours::textMuted);
    g.setFont (font (10.0f, true));
    g.drawText (title, r.reduced (6.0f, 3.0f), juce::Justification::topLeft);
}
} // namespace

// ---- meter ------------------------------------------------------------------------------------------------

void LevelMeter::push (float rmsDb, float peakLinear)
{
    level = juce::jmax (rmsDb, level - 1.6f);
    peak = juce::jmax (juce::Decibels::gainToDecibels (peakLinear, -120.0f), peak - 0.5f);
    repaint();
}

void LevelMeter::paint (juce::Graphics& g)
{
    auto r = getLocalBounds().toFloat();
    g.setColour (colours::textMuted);
    g.setFont (font (11.0f, true));
    g.drawText (title, r.removeFromTop (16.0f), juce::Justification::centred);
    r.removeFromTop (2.0f);
    auto scale = r.removeFromLeft (20.0f);
    const auto y = [&r] (float db) { return r.getY() + r.getHeight() * juce::jlimit (0.0f, 1.0f, (6.0f - db) / 66.0f); };
    g.setColour (colours::panel);
    g.fillRoundedRectangle (r, 3.0f);
    g.setFont (font (9.5f));
    for (const int db : { 6, 0, -6, -12, -18, -24, -36, -48, -60 })
    {
        g.setColour (colours::panelEdge);
        g.drawHorizontalLine (juce::roundToInt (y ((float) db)), r.getX(), r.getRight());
        g.setColour (colours::textMuted);
        g.drawText (juce::String (db), scale.withY (y ((float) db) - 6.0f).withHeight (12.0f).withTrimmedRight (3.0f), juce::Justification::centredRight);
    }
    if (level > -60.0f)
    {
        juce::ColourGradient grad (colours::meterHigh, 0.0f, y (0.0f), colours::meterLow, 0.0f, y (-40.0f), false);
        grad.addColour (0.35, colours::meterMid);
        g.setGradientFill (grad);
        g.fillRect (juce::Rectangle<float> (r.getX() + 2.0f, y (level), r.getWidth() - 4.0f, r.getBottom() - y (level)));
    }
    if (peak > -60.0f)
    {
        g.setColour (peak > -0.1f ? colours::warning : colours::textPrimary);
        g.fillRect (juce::Rectangle<float> (r.getX() + 2.0f, y (peak) - 0.75f, r.getWidth() - 4.0f, 1.5f));
    }
    g.setColour (colours::panelEdge);
    g.drawRoundedRectangle (r, 3.0f, 1.0f);
}

// ---- spectra ----------------------------------------------------------------------------------------------

void paintMeanSpectra (juce::Graphics& g, juce::Rectangle<float> r, const SignalFeed& feed, juce::Colour source, juce::Colour result, bool atWork)
{
    const auto x = [&r] (double hz) { return r.getX() + r.getWidth() * (float) (std::log (hz / 60.0) / std::log (20000.0 / 60.0)); };
    const auto y = [&r] (float db) { return r.getY() + (r.getHeight() - 14.0f) * juce::jlimit (0.0f, 1.0f, (5.0f - db) / 60.0f); };
    g.setFont (font (9.5f));
    for (const int hz : { 100, 200, 500, 1000, 2000, 5000, 10000 })
    {
        g.setColour (colours::panelEdge.withAlpha (0.6f));
        g.drawVerticalLine (juce::roundToInt (x (hz)), r.getY(), r.getBottom() - 14.0f);
        g.setColour (colours::textMuted);
        g.drawText (hz >= 1000 ? juce::String (hz / 1000) + "k" : juce::String (hz), juce::Rectangle<float> (x (hz) - 12.0f, r.getBottom() - 13.0f, 24.0f, 12.0f), juce::Justification::centred);
    }
    for (int db = 0; db >= -50; db -= 10)
    {
        g.setColour (colours::panelEdge.withAlpha (db == 0 ? 1.0f : 0.5f));
        g.drawHorizontalLine (juce::roundToInt (y ((float) db)), r.getX(), r.getRight());
        g.setColour (colours::textMuted);
        g.drawText (juce::String (db), juce::Rectangle<float> (r.getX() + 2.0f, y ((float) db) - 12.0f, 30.0f, 12.0f), juce::Justification::centredLeft);
    }
    if (! atWork)
        return;
    // The mean of every band over the moments that are not silent.
    std::array<double, (std::size_t) SignalFeed::kRows> in {}, out {};
    double count = 0.0, top = -120.0;
    for (int age = 0; age < juce::jmin (SignalFeed::kColumns, feed.columnsWritten()); ++age)
    {
        const auto& c = feed.column (age);
        if (*std::max_element (c.inDb.begin(), c.inDb.end()) < -60.0f)
            continue;
        count += 1.0;
        for (std::size_t b = 0; b < in.size(); ++b)
        {
            in[b] += c.inDb[b];
            out[b] += c.outDb[b];
        }
    }
    if (count < 1.0)
        return;
    for (std::size_t b = 0; b < in.size(); ++b)
        top = juce::jmax (top, in[b] / count, out[b] / count);
    for (const bool made : { false, true })
    {
        juce::Path p;
        bool begun = false;
        for (int b = 0; b < SignalFeed::kRows; ++b)
            if (const double hz = SignalFeed::rowHz (b); hz >= 60.0)
            {
                const float px = x (hz), py = y ((float) ((made ? out : in)[(std::size_t) b] / count - top));
                begun ? p.lineTo (px, py) : p.startNewSubPath (px, py);
                begun = true;
            }
        g.setColour (made ? result : source);
        g.strokePath (p, juce::PathStrokeType (made ? 2.2f : 1.3f, juce::PathStrokeType::curved));
    }
}

// ---- performance ------------------------------------------------------------------------------------------

PerformanceView::PerformanceView (const SignalFeed& f) : feed (f)
{
    setTitle ("Performance");
    setTooltip ("Left: your voice (grey) and the converted one (violet) over the last eight seconds, and the pitch of both. Right: the envelope of the sound at hand; "
                "the bar below says how much the reference knows about such sounds.");
}

void PerformanceView::setNatural (bool n)
{
    if (n == natural)
        return;
    natural = n;
    setTooltip (n ? "Left: your voice (grey) and the new one (violet) over the last eight seconds, and the pitch of both. Right: the mean spectrum of both over the last seconds, without the pauses."
                  : "Left: your voice (grey) and the converted one (violet) over the last eight seconds, and the pitch of both. Right: the envelope of the sound at hand; "
                    "the bar below says how much the reference knows about such sounds.");
    repaint();
}

void PerformanceView::paint (juce::Graphics& g)
{
    auto r = getLocalBounds().toFloat().reduced (10.0f, 8.0f);
    auto right = r.removeFromRight (r.getWidth() * 0.38f);
    r.removeFromRight (12.0f);
    paintWave (g, r.removeFromTop (r.getHeight() * 0.42f));
    r.removeFromTop (8.0f);
    paintPitch (g, r);
    if (! natural)
        return paintEnvelopes (g, right);
    frameOf (g, right, "MEAN SPECTRUM, LAST SECONDS");
    paintMeanSpectra (g, right.reduced (10.0f, 8.0f).withTrimmedTop (16.0f), feed, kSourceColour, kTargetColour, true);
}

void PerformanceView::paintWave (juce::Graphics& g, juce::Rectangle<float> r)
{
    frameOf (g, r, "WAVEFORM");
    const float mid = r.getCentreY(), half = r.getHeight() * 0.48f, w = r.getWidth() / (float) SignalFeed::kColumns;
    const auto y = [&] (float v) { return mid - half * (v >= 0.0f ? 1.0f : -1.0f) * std::pow (juce::jmin (1.0f, std::abs (v)), 0.6f); };
    for (const bool result : { false, true })
    {
        juce::Path p;
        for (int i = 0; i < SignalFeed::kColumns; ++i)
        {
            const auto& c = feed.column (SignalFeed::kColumns - 1 - i);
            const float top = y (result ? c.outHigh : c.inHigh), bottom = y (result ? c.outLow : c.inLow);
            p.addRectangle (r.getX() + w * (float) i, top, w + 0.3f, juce::jmax (0.6f, bottom - top));
        }
        g.setColour (result ? kTargetColour.withAlpha (0.72f) : kSourceColour.withAlpha (0.45f));
        g.fillPath (p);
    }
}

void PerformanceView::paintPitch (juce::Graphics& g, juce::Rectangle<float> r)
{
    frameOf (g, r, "PITCH");
    constexpr double low = 55.0, high = 1200.0;
    const auto y = [&r] (double hz) { return r.getBottom() - r.getHeight() * (float) (std::log (hz / low) / std::log (high / low)); };
    g.setFont (font (9.5f));
    for (const double hz : { 65.406, 130.813, 261.626, 523.251, 1046.5 })
    {
        g.setColour (colours::panelEdge.withAlpha (0.6f));
        g.drawHorizontalLine (juce::roundToInt (y (hz)), r.getX(), r.getRight());
        g.setColour (colours::textMuted);
        g.drawText (noteName (hz), juce::Rectangle<float> (r.getRight() - 26.0f, y (hz) - 12.0f, 24.0f, 11.0f), juce::Justification::centredRight);
    }
    const auto& track = feed.pitches();
    for (const bool result : { false, true })
    {
        juce::Path p;
        double last = -10.0;
        for (const auto& t : track)
        {
            const float hz = result ? t.target : t.source;
            const float x = r.getRight() - (float) ((feed.columnsWritten() - t.column) / SignalFeed::kColumns) * r.getWidth();
            if (hz < low || hz > high || x < r.getX())
            {
                last = -10.0;
                continue;
            }
            if (t.column - last > 6.0)
                p.startNewSubPath (x, y (hz));
            else
                p.lineTo (x, y (hz));
            last = t.column;
        }
        g.setColour (result ? kTargetColour : kSourceColour);
        g.strokePath (p, juce::PathStrokeType (result ? 2.0f : 1.4f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
    }
    const auto& t = feed.telemetry().frame;
    g.setFont (font (11.0f, true));
    g.setColour (kSourceColour);
    g.drawText (t.sourceF0 > 0.0 ? noteName (t.sourceF0) + "  " + hertz (t.sourceF0) : juce::String(), r.reduced (6.0f, 4.0f).removeFromBottom (14.0f), juce::Justification::centredLeft);
    g.setColour (kTargetColour);
    g.drawText (t.targetF0 > 0.0 ? noteName (t.targetF0) + "  " + hertz (t.targetF0) : juce::String(), r.reduced (6.0f, 4.0f).removeFromBottom (14.0f).withTrimmedLeft (110.0f), juce::Justification::centredLeft);
}

void PerformanceView::paintEnvelopes (juce::Graphics& g, juce::Rectangle<float> r)
{
    auto bars = r.removeFromBottom (66.0f);
    r.removeFromBottom (6.0f);
    frameOf (g, r, "ENVELOPE");
    const auto& f = feed.telemetry().frame;
    const auto& axis = voice::bandAxis();
    const auto x = [&r] (double hz) { return r.getX() + r.getWidth() * (float) (std::log (hz / 60.0) / std::log (20000.0 / 60.0)); };
    g.setFont (font (9.5f));
    for (const int hz : { 100, 200, 500, 1000, 2000, 5000, 10000 })
    {
        g.setColour (colours::panelEdge.withAlpha (0.6f));
        g.drawVerticalLine (juce::roundToInt (x (hz)), r.getY(), r.getBottom());
        g.setColour (colours::textMuted);
        g.drawText (hz >= 1000 ? juce::String (hz / 1000) + "k" : juce::String (hz), juce::Rectangle<float> (x (hz) - 12.0f, r.getBottom() - 13.0f, 24.0f, 12.0f), juce::Justification::centred);
    }
    if (f.frame >= 0)
    {
        const bool voiced = f.sourceF0 > 0.0;
        const auto curve = [&] (const voice::Envelope& e, double f0) {
            juce::Path p;
            for (int b = 0; b < voice::kBands; ++b)
            {
                const auto i = (std::size_t) b;
                // Partials and noise as levels in half a critical band.
                const double width = axis.edge[i + 1] - axis.edge[i];
                double power = std::pow (10.0, 0.1 * e.noise[i]) * width;
                if (voiced && f0 > 0.0)
                    power += 0.5 * std::pow (10.0, 0.1 * e.harmonic[i]) * std::max (1.0, width / f0);
                const float db = (float) (10.0 * std::log10 (power + 1.0e-12));
                const float yy = r.getY() + r.getHeight() * juce::jlimit (0.0f, 1.0f, (-10.0f - db) / 85.0f);
                if (b == 0)
                    p.startNewSubPath (x (axis.centre[i]), yy);
                else
                    p.lineTo (x (axis.centre[i]), yy);
            }
            return p;
        };
        g.setColour (kSourceColour);
        g.strokePath (curve (f.source, f.sourceF0), juce::PathStrokeType (1.4f));
        g.setColour (kTargetColour);
        g.strokePath (curve (f.target, f.targetF0), juce::PathStrokeType (2.2f, juce::PathStrokeType::curved));
    }
    const auto gauge = [&] (const char* name, float share, const juce::String& text, juce::Colour colour) {
        auto bar = bars.removeFromTop (22.0f);
        g.setColour (colours::textMuted);
        g.setFont (font (10.0f, true));
        g.drawText (name, bar.removeFromLeft (170.0f), juce::Justification::centredLeft);
        g.setColour (colours::textSecondary);
        g.drawText (text, bar.removeFromRight (48.0f), juce::Justification::centredRight);
        bar = bar.reduced (4.0f, 7.0f);
        g.setColour (colours::background);
        g.fillRoundedRectangle (bar, 3.0f);
        g.setColour (colour);
        g.fillRoundedRectangle (bar.withWidth (bar.getWidth() * juce::jlimit (0.0f, 1.0f, share)), 3.0f);
    };
    const auto percent = [] (float x) { return juce::String (juce::roundToInt (100.0f * x)) + " %"; };
    gauge ("REFERENCE KNOWS THIS SOUND", f.confidence, percent (f.confidence), f.confidence > 0.6f ? colours::good : (f.confidence > 0.3f ? colours::meterMid : colours::warning));
    gauge ("WAY TO THE VOICE (2 S)", f.identity, percent (f.identity), kTargetColour);
    gauge ("DISTANCE FROM IT (2 S)", f.drift / 12.0f, juce::String (f.drift, 1) + " dB", colours::metalLight);
}

// ---- spectrogram ------------------------------------------------------------------------------------------

SpectrogramView::SpectrogramView (const SignalFeed& f) : feed (f)
{
    const char* names[] = { "SOURCE", "RESULT", "CHANGE" };
    const char* tips[] = { "Your voice.", "The converted voice.", "Where the conversion adds (bright) and takes away (dark)." };
    for (int i = 0; i < 3; ++i)
    {
        auto& b = buttons[(std::size_t) i];
        b.setButtonText (names[i]);
        b.setTooltip (tips[i]);
        b.setClickingTogglesState (true);
        b.setRadioGroupId (0x5350);
        b.setColour (juce::TextButton::buttonOnColourId, colours::accent.withAlpha (0.6f));
        b.onClick = [this, i] { if (buttons[(std::size_t) i].getToggleState()) setSource (i); };
        addAndMakeVisible (b);
    }
    buttons[1].setToggleState (true, juce::dontSendNotification);
    setTitle ("Spectrogram");
}

void SpectrogramView::setSource (int s)
{
    source = s;
    drawn = 0;
    refresh();
}

void SpectrogramView::resized()
{
    auto r = getLocalBounds().reduced (12, 10).removeFromTop (22);
    for (auto& b : buttons)
        b.setBounds (r.removeFromLeft (78).reduced (2, 0));
}

void SpectrogramView::refresh()
{
    const int total = feed.columnsWritten();
    int count = juce::jmin (total - drawn, SignalFeed::kColumns);
    if (count <= 0)
        return;
    image.moveImageSection (0, 0, count, 0, SignalFeed::kColumns - count, SignalFeed::kRows);
    juce::Image::BitmapData data (image, juce::Image::BitmapData::readWrite);
    for (int i = 0; i < count; ++i)
    {
        const auto& c = feed.column (count - 1 - i);
        const int x = SignalFeed::kColumns - count + i;
        for (int row = 0; row < SignalFeed::kRows; ++row)
        {
            const float in = c.inDb[(std::size_t) row], out = c.outDb[(std::size_t) row];
            const float v = source == 0 ? (in + 105.0f) / 95.0f : (source == 1 ? (out + 105.0f) / 95.0f : 0.5f + juce::jlimit (-0.5f, 0.5f, (out - in) / 60.0f) * juce::jlimit (0.0f, 1.0f, (juce::jmax (in, out) + 95.0f) / 25.0f));
            data.setPixelColour (x, SignalFeed::kRows - 1 - row, heat (juce::jlimit (0.0f, 1.0f, v)));
        }
    }
    drawn = total;
    repaint();
}

void SpectrogramView::paint (juce::Graphics& g)
{
    auto r = getLocalBounds().toFloat().reduced (10.0f, 8.0f);
    r.removeFromTop (26.0f);
    auto axis = r.removeFromLeft (30.0f);
    g.setImageResamplingQuality (juce::Graphics::mediumResamplingQuality);
    g.drawImage (image, r, juce::RectanglePlacement::stretchToFit);
    const auto y = [&r] (double hz) {
        return r.getBottom() - r.getHeight() * (float) (std::log (juce::jlimit (SignalFeed::kLowHz, SignalFeed::kHighHz, hz) / SignalFeed::kLowHz) / std::log (SignalFeed::kHighHz / SignalFeed::kLowHz));
    };
    g.setFont (font (9.5f));
    g.setColour (colours::textMuted);
    for (const int hz : { 50, 100, 200, 500, 1000, 2000, 5000, 10000 })
        g.drawText (hz >= 1000 ? juce::String (hz / 1000) + "k" : juce::String (hz), axis.withY (y (hz) - 6.0f).withHeight (12.0f).withTrimmedRight (4.0f), juce::Justification::centredRight);
}
} // namespace zygote::ui
