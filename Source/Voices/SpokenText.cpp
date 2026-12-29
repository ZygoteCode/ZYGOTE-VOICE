#include "Voices/SpokenText.h"

namespace zygote::voices
{
void SpokenText::follow (const juce::File& f)
{
    if (isOf (f))
        return;
    *this = {};
    file = f;
    size = f.getSize();
    changed = f.getLastModificationTime().toMilliseconds();
}

bool SpokenText::isAhead() const
{
    const auto& w = script.words;
    return text != juce::String::fromUTF8 (script.text().c_str()) || (right && std::any_of (w.begin(), w.end(), [] (const auto& word) { return word.sure < 1.0f; }));
}

juce::ValueTree SpokenText::save() const
{
    juce::ValueTree t (kType);
    t.setProperty ("file", file.getFullPathName(), nullptr);
    t.setProperty ("size", size, nullptr);
    t.setProperty ("changed", changed, nullptr);
    t.setProperty ("language", juce::String (script.language), nullptr);
    t.setProperty ("right", right, nullptr);
    t.setProperty ("text", text, nullptr);
    juce::StringArray lines;
    for (const auto& w : script.words)
        lines.add (juce::String (w.start, 2) + " " + juce::String (w.end, 2) + " " + juce::String (w.sure, 4) + " " + juce::String::fromUTF8 (w.text.c_str()));
    t.setProperty ("words", lines.joinIntoString ("\n"), nullptr);
    return t;
}

SpokenText SpokenText::load (const juce::ValueTree& t)
{
    SpokenText s;
    if (! t.hasType (kType) || ! juce::File::isAbsolutePath (t.getProperty ("file").toString()))
        return s;
    s.file = juce::File (t.getProperty ("file").toString());
    s.size = t.getProperty ("size");
    s.changed = t.getProperty ("changed");
    s.script.language = t.getProperty ("language").toString().toStdString();
    s.right = t.getProperty ("right", false);
    s.text = t.getProperty ("text").toString();
    double last = 0.0;
    for (const auto& line : juce::StringArray::fromLines (t.getProperty ("words").toString()))
    {
        const auto parts = juce::StringArray::fromTokens (line, " ", {});
        if (parts.size() < 4)
            continue;
        const auto number = [&parts] (int i, double low, double high) { const double v = parts[i].getDoubleValue(); return std::isfinite (v) ? juce::jlimit (low, high, v) : low; };
        const double start = number (0, last, 86400.0);
        s.script.words.push_back ({ parts[3].toStdString(), start, number (1, start, 86400.0), (float) number (2, 0.0, 1.0) });
        last = start;
    }
    return s;
}
} // namespace zygote::voices
