#pragma once

#include <juce_audio_formats/juce_audio_formats.h>

namespace zygote::voices
{
/** Writes a sound into a file whose extension says what it shall be: WAV and FLAC with 24 bits, OGG Vorbis, and MP3 and M4A (AAC) with the encoders that Windows has. */
class SoundWriter
{
public:
    virtual ~SoundWriter() = default;
    /** Extensions without their dot, the usual one first. */
    [[nodiscard]] static const juce::StringArray& kinds();
    /** says: what the file tells about itself, by the names of juce::WavAudioFormat (comment, software, keywords); every kind keeps at least the comment. Null with a reason. */
    [[nodiscard]] static std::unique_ptr<SoundWriter> open (const juce::File& file, double rate, int channels, const std::unordered_map<juce::String, juce::String>& says, juce::String& problem);

    virtual bool write (const juce::AudioBuffer<float>& b, int n) = 0;
    /** The file is whole. Without it, it is not. */
    virtual bool finish() = 0;
};
} // namespace zygote::voices
