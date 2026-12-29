#pragma once

#include "Networks/NetworkStore.h"
#include "Voices/VoiceFile.h"

#include <juce_events/juce_events.h>

#include <atomic>

namespace zygote::voices
{
/** Makes a voice from recordings on a thread of its own: reads, checks, analyses, listens, fits one operator per quality. Nothing
    leaves the computer. */
class VoiceMaker final : private juce::Thread, private juce::AsyncUpdater
{
public:
    VoiceMaker();
    ~VoiceMaker() override;

    struct Order
    {
        std::vector<juce::File> files;       // wav, aiff, flac, ogg, mp3
        std::vector<Recording> recordings;   // in place of files: a voice that is fitted again
        juce::AudioBuffer<float> captured;   // or what was recorded in the plug-in
        double capturedRate = 0.0;
        VoiceFile voice;                     // id, name, tags, consent
        juce::File target;
        double hold = 1.0;                   // see buildVoice()
    };
    /** False while another voice is being made, or without consent. onFinished is called on the message thread. */
    bool start (Order order);
    void cancel() { signalThreadShouldExit(); }
    [[nodiscard]] bool isBusy() const { return isThreadRunning(); }
    [[nodiscard]] double getProgress() const noexcept { return progress.load(); }
    [[nodiscard]] juce::String getStage() const;
    std::function<void (const juce::Result&, const juce::File&)> onFinished;

    /** The work itself, for tests and tools: runs on the calling thread. keepGoing (0..1, stage) may return false. */
    static juce::Result make (Order& order, const networks::NetworkStore& nets, const std::function<bool (double, const juce::String&)>& keepGoing);

private:
    void run() override;
    void handleAsyncUpdate() override;
    juce::SharedResourcePointer<networks::NetworkStore> nets;
    Order job;
    juce::Result result { juce::Result::ok() };
    std::atomic<double> progress { 0.0 };
    juce::CriticalSection stageLock;
    juce::String stage;
};
} // namespace zygote::voices
