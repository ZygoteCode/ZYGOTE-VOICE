#pragma once

#include "Large/Scribe.h"

#include <juce_data_structures/juce_data_structures.h>

namespace zygote::voices
{
/** What is said in the file at hand: written down by the scribe (Large/Scribe.h), perhaps corrected by the user. The restoration reads it. The processor owns it, so that it outlives the window, and
    the session keeps it. */
struct SpokenText
{
    juce::File file; // whose text this is, and in which state of the file
    juce::int64 size = 0, changed = 0;
    large::Script script; // the words with their times
    juce::String text;    // as it stands in the window: it may be ahead of the script until the words are looked for again
    bool right = false;   // the user has read all of it and says that it is right
    juce::String problem; // why the scribe could not do his work the last time; not saved

    [[nodiscard]] bool isOf (const juce::File& f) const { return f != juce::File() && f == file && f.getSize() == size && f.getLastModificationTime().toMilliseconds() == changed; }
    /** Another file, or the same one with another content: nobody knows yet what is said in it. */
    void follow (const juce::File& f);
    /** Somebody has changed it, or says that it is right, since its words were last looked for. */
    [[nodiscard]] bool isAhead() const;

    static constexpr const char* kType = "SpokenText";
    [[nodiscard]] juce::ValueTree save() const;
    [[nodiscard]] static SpokenText load (const juce::ValueTree& tree);
};
} // namespace zygote::voices
