#pragma once

#include "DSP/Engine/VoiceEngine.h"

#include <juce_audio_formats/juce_audio_formats.h>

#include <vector>

namespace zygote::voices
{
/** The confirmation that the voice may be used. No voice is made without it; whose voice it is and why are for the user's own notes. */
struct Consent
{
    bool confirmed = false;
    juce::String person, reason, date;
    [[nodiscard]] bool valid() const { return confirmed; }
};

/** What the reference is good for, measured, not judged. */
struct Report
{
    double seconds = 0.0, voicedSeconds = 0.0; // audible
    double lowestHz = 0.0, highestHz = 0.0, medianHz = 0.0;
    double bandwidthHz = 20000.0;
    double noiseDb = 0.0;    // background under the loud passages
    double clipped = 0.0;    // share of samples at full scale
    double held = 0.0;       // share of the voice that holds notes
    std::array<double, 3> registers {}; // share of the voiced time in the low, middle and high third of the range
    voice::FitReport fit;               // how well the voice tells sentences that were kept back
    std::array<float, (std::size_t) voice::kEnvelope> colour {}; // mean envelope of the voiced sounds, dB relative to their loudness
    /** Distance of two mean colours in dB per band between 100 Hz and 10 kHz, partials and breath apart. */
    [[nodiscard]] std::array<double, 2> distanceTo (const Report& other) const;
    juce::StringArray advice;
};

struct Recording
{
    juce::String name;
    juce::MemoryBlock flac;
    double seconds = 0.0;
};

/** A voice on the disk: a ZIP file with voice.json, the fitted operators and (unless it was exported without them) the recordings
    it was made from, so that it can be fitted again when the networks change. */
struct VoiceFile
{
    juce::String id, name, notes, created, appVersion, networks;
    juce::StringArray tags;
    juce::String kind; // "zero-shot", "several references", "trained"
    Consent consent;
    Report report;
    std::vector<Recording> recordings;
    std::array<juce::MemoryBlock, (std::size_t) voice::kNumQualities> models; // as storeModel() writes them

    static constexpr const char* kExtension = ".zvoice";
    [[nodiscard]] juce::Result write (const juce::File& file, bool withRecordings = true) const;
    /** headerOnly: no recordings and no models, for lists. */
    [[nodiscard]] static juce::Result read (const juce::File& file, VoiceFile& out, bool headerOnly = false);
    /** Voice for the engine; null when it was fitted to other networks. */
    [[nodiscard]] std::shared_ptr<const voice::VoiceSet> forEngine (const std::array<voice::QualitySetup, (std::size_t) voice::kNumQualities>& setups, const juce::String& revision) const;
};

[[nodiscard]] juce::MemoryBlock storeModel (const voice::VoiceModel& m);
[[nodiscard]] std::shared_ptr<const voice::VoiceModel> loadModel (const juce::MemoryBlock& data, std::shared_ptr<const voice::CoreNet> core);
} // namespace zygote::voices
