#pragma once

#include "DSP/Engine/VoiceEngine.h"
#include "Large/Rvc/Cleanup.h"
#include "Large/Rvc/Rvc.h"
#include "Voices/SpokenText.h"

#include <juce_audio_formats/juce_audio_formats.h>
#include <juce_events/juce_events.h>

#include <atomic>

namespace zygote::voices
{
/** Offline render: converts a sound file into a new one on a thread of its own, always in the High quality, with the settings and voices
    of the plug-in. The light engine recolours the recording; the large one lets it work out what every moment should become and then makes all
    of the sound anew (Large/LargeEngine.h); the natural one copies the voice from its recordings (Large/Natural.h). The result is marked as synthetic (metadata of the file). */
class FileRenderer final : private juce::Thread, private juce::AsyncUpdater
{
public:
    FileRenderer();
    ~FileRenderer() override;

    struct Order
    {
        juce::File input, output; // the extension of the output says what is written (SoundFile.h)
        voice::ParamSet parameters;
        std::array<std::shared_ptr<const voice::VoiceSet>, (std::size_t) voice::VoiceEngine::kSlots> voices;
        std::array<voice::QualitySetup, (std::size_t) voice::kNumQualities> setups;
        juce::String voiceName, voiceId; // for the metadata
        std::shared_ptr<const voice::KnownSource> profile;
        bool large = false;
        large::LargeNets::Setup nets; // for the large engine
        /** A voice of RVC or Applio in place of our own: it says what the file says, mended first if that is wanted. Of the parameters only those of its own section count, the levels and Mix. */
        struct Rvc
        {
            large::RvcVoice voice;
            large::RvcSettings settings;
            large::Cleanup cleanup = large::Cleanup::Off;
            double decibels = 12.0; // that it takes away at the most
            /** As the parameters have them. */
            void follow (const voice::ParamSet& p);
        };
        std::shared_ptr<const Rvc> rvc;
        /** The natural engine: a voice file with its recordings. The voice itself says or sings what the file says; Pitch Mode, Transpose, Material, Identity Similarity,
            Expression, Emotion and Breath Preservation and Volume Envelope count, the rest of the light engine does not. */
        juce::File natural;
        bool himself = false; // the natural engine without another voice: a bad recording is said or sung anew by its own voice, as it is heard in the rest of the recording
        /** What is said in the file, for a restoration with the natural engine. */
        struct Text
        {
            bool scribe = false;     // he is installed: he writes down what nobody has written yet, and looks for the words that the user has changed
            bool only = false;       // write it down and do nothing else
            juce::String language;   // "it", ..; empty: whatever it sounds like
            SpokenText known;        // as far as it is known
        } text;
    };
    static constexpr double kLongest = 20.0 * 60.0; // seconds, for the large engine: it keeps the whole file in memory
    bool start (Order order);
    void cancel() { signalThreadShouldExit(); }
    [[nodiscard]] bool isBusy() const { return isThreadRunning(); }
    [[nodiscard]] double getProgress() const noexcept { return progress.load(); }
    /** Seconds of work for a second of sound, of the last file that was finished. */
    [[nodiscard]] double getCost() const noexcept { return cost.load(); }
    std::function<void (const juce::Result&, const juce::File&)> onFinished;

    /** What was said in the last file, once somebody has written it down or looked for it again; whoever takes it gets it once. Not while a file is being worked on. */
    [[nodiscard]] std::shared_ptr<const SpokenText> takeText();
    /** said: gets the text of the file, when the scribe has been at work. shop: where the networks of a voice of RVC stay open for the next file. */
    static juce::Result render (const Order& order, const std::function<bool (double)>& keepGoing, SpokenText* said = nullptr, std::unique_ptr<large::RvcWorkshop>* shop = nullptr);
    /** What the file says about itself: RIFF INFO and a machine-readable statement (docs/legal/consent_and_provenance.md). */
    [[nodiscard]] static std::unordered_map<juce::String, juce::String> provenance (const Order& order);

private:
    void run() override;
    void handleAsyncUpdate() override;
    Order job;
    juce::Result result { juce::Result::ok() };
    std::shared_ptr<const SpokenText> spoken;
    std::unique_ptr<large::RvcWorkshop> workshop;
    std::atomic<double> progress { 0.0 }, cost { 0.0 };
};
} // namespace zygote::voices
