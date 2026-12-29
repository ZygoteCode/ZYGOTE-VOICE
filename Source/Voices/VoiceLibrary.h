#pragma once

#include "Voices/VoiceFile.h"

#include <vector>

namespace zygote::voices
{
/** The voices in the user's folder. Message thread only. */
class VoiceLibrary
{
public:
    struct Entry
    {
        juce::File file;
        VoiceFile header; // without recordings and operators
    };
    void refresh();
    [[nodiscard]] const std::vector<Entry>& voices() const noexcept { return list; }
    [[nodiscard]] const Entry* find (const juce::String& id) const;
    /** Files in the folder that are no usable voices, with the reason. */
    [[nodiscard]] const juce::StringArray& problems() const noexcept { return wrong; }

    /** File for a new voice of this name. */
    [[nodiscard]] static juce::File fileFor (const juce::String& name);
    juce::Result import (const juce::File& file);
    juce::Result rename (const juce::String& id, const juce::String& name, const juce::StringArray& tags, const juce::String& notes);
    /** Deletes for good: the file is overwritten with zeros first, and it does not go to the recycle bin. */
    juce::Result destroy (const juce::String& id);
    juce::Result exportTo (const juce::String& id, const juce::File& target, bool withRecordings) const;

    [[nodiscard]] static juce::File folder();
    /** Tests only: another folder (empty = default). */
    static void setFolderOverride (const juce::File& f);

private:
    std::vector<Entry> list;
    juce::StringArray wrong;
};
} // namespace zygote::voices
