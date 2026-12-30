#pragma once

#include "DSP/Engine/Parameters.h"

#include <juce_gui_basics/juce_gui_basics.h>

namespace zygote::ui
{
/** Visual identity shared with ZYGOTE COMP: dark graphite, restrained metal, one colour per section. Text colours keep at
    least 7:1 contrast against the panels. Colour never carries a meaning alone: every section also shows its name. */
namespace colours
{
    inline const juce::Colour background    { 0xff15171b };
    inline const juce::Colour panel         { 0xff1d2026 };
    inline const juce::Colour panelRaised   { 0xff252930 };
    inline const juce::Colour panelEdge     { 0xff32373f };
    inline const juce::Colour metalLight    { 0xffc9ced6 };
    inline const juce::Colour metalDark     { 0xff4a5059 };
    inline const juce::Colour textPrimary   { 0xffe8eaee };
    inline const juce::Colour textSecondary { 0xffa3aab5 };
    inline const juce::Colour textMuted     { 0xff7d8590 };
    inline const juce::Colour accent        { 0xff62c6e4 };
    inline const juce::Colour good          { 0xff5fd394 };
    inline const juce::Colour warning       { 0xffe8615a };
    inline const juce::Colour meterLow      { 0xff4fbf8a };
    inline const juce::Colour meterMid      { 0xffe2c24f };
    inline const juce::Colour meterHigh     { 0xffe8615a };
} // namespace colours

inline juce::Colour colourOf (voice::Section s)
{
    using voice::Section;
    switch (s)
    {
        case Section::Restoration: return juce::Colour (0xfff28f7c);
        case Section::Identity: return juce::Colour (0xffad86f5);
        case Section::Pitch: return juce::Colour (0xff62c6e4);
        case Section::Performance: return juce::Colour (0xfff0aa3c);
        case Section::Lane: return juce::Colour (0xff5fd394);
        case Section::Rvc:
        case Section::RvcFile: return juce::Colour (0xff7fb2f5);
        case Section::Global: break;
    }
    return colours::metalLight;
}

inline juce::Font font (float height, bool bold = false)
{
    return juce::Font (juce::FontOptions ("Segoe UI", height, bold ? juce::Font::bold : juce::Font::plain));
}

inline juce::Font displayFont (float height)
{
    return juce::Font (juce::FontOptions ("Segoe UI Semibold", height, juce::Font::plain)).withExtraKerningFactor (0.06f);
}

/** Recessed panel with a soft top highlight. */
inline void drawPanel (juce::Graphics& g, juce::Rectangle<float> r, float corner = 8.0f)
{
    g.setColour (colours::panel);
    g.fillRoundedRectangle (r, corner);
    juce::ColourGradient sheen (juce::Colours::white.withAlpha (0.035f), r.getX(), r.getY(),
                                juce::Colours::transparentWhite, r.getX(), r.getY() + r.getHeight() * 0.35f, false);
    g.setGradientFill (sheen);
    g.fillRoundedRectangle (r, corner);
    g.setColour (colours::panelEdge);
    g.drawRoundedRectangle (r.reduced (0.5f), corner, 1.0f);
}

inline juce::String hertz (double hz) { return hz <= 0.0 ? juce::String ("-") : (hz < 99.95 ? juce::String (hz, 1) : juce::String (juce::roundToInt (hz))) + " Hz"; }
/** Name of the nearest note, equal temperament at 440 Hz. */
inline juce::String noteName (double hz)
{
    if (hz <= 0.0)
        return "-";
    static constexpr const char* names[] = { "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B" };
    const int n = juce::roundToInt (69.0 + 12.0 * std::log2 (hz / 440.0));
    return juce::String (names[((n % 12) + 12) % 12]) + juce::String (n / 12 - 1);
}
} // namespace zygote::ui
