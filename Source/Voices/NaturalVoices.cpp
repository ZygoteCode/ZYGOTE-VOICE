#include "Voices/NaturalVoices.h"

#include "Voices/VoiceFile.h"

#include <juce_audio_formats/juce_audio_formats.h>

namespace zygote::voices
{
namespace
{
/** The recordings of a voice one after the other, at 44.1 kHz, as much of them as the natural engine listens to. */
juce::Result recordingsOf (const juce::File& file, std::vector<float>& out)
{
    VoiceFile v;
    if (const auto r = VoiceFile::read (file, v); r.failed())
        return r;
    juce::AudioFormatManager formats;
    formats.registerBasicFormats();
    const auto most = (std::size_t) (large::NaturalVoice::kLongest * 44100.0);
    for (const auto& k : v.recordings)
    {
        const std::unique_ptr<juce::AudioFormatReader> in (formats.createReaderFor (std::make_unique<juce::MemoryInputStream> (k.flac, false)));
        if (in == nullptr || in->lengthInSamples <= 0 || in->sampleRate < 7900.0 || out.size() >= most)
            continue;
        const auto n = (int) std::min (in->lengthInSamples, (juce::int64) ((double) (most - out.size()) / 44100.0 * in->sampleRate) + 1);
        const int channels = (int) std::min (in->numChannels, 2u);
        juce::AudioBuffer<float> b (channels, n);
        in->read (&b, 0, n, 0, true, channels > 1);
        std::vector<float> x (b.getReadPointer (0), b.getReadPointer (0) + n);
        for (int c = 1; c < channels; ++c)
            for (int i = 0; i < n; ++i)
                x[(std::size_t) i] = 0.5f * (x[(std::size_t) i] + b.getSample (c, i));
        auto y = large::resample (x, in->sampleRate, 44100.0);
        large::evenOut (y); // one may have been recorded louder than the other
        out.insert (out.end(), y.begin(), y.end());
    }
    return out.empty() ? juce::Result::fail ("The voice " + v.name + " has come without its recordings, and the natural engine copies it from them.") : juce::Result::ok();
}
} // namespace

juce::Result naturalVoiceOf (large::LargeNets& nets, const juce::File& file, large::NaturalVoice& out, const large::Progress& progress)
{
    std::vector<float> reference;
    if (const auto r = recordingsOf (file, reference); r.failed())
        return r;
    const auto key = large::NaturalVoice::keyFor (nets, reference);
    const std::filesystem::path beside (file.withFileExtension (kHeard).getFullPathName().toWideCharPointer());
    if (large::NaturalVoice::load (beside, key, out))
        return juce::Result::ok();
    std::string error;
    if (! large::NaturalVoice::make (nets, std::move (reference), out, progress, error))
        return juce::Result::fail (error);
    (void) out.store (beside, key); // without it the next time takes a few seconds longer
    return juce::Result::ok();
}
} // namespace zygote::voices
