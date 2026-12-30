#pragma once

#include <juce_audio_processors/juce_audio_processors.h>

#include "DSP/Engine/VoiceEngine.h"
#include "Networks/LargeStore.h"
#include "Networks/NetworkStore.h"
#include "Parameters/ParameterLayout.h"
#include "Presets/PresetManager.h"
#include "Utilities/EditHistory.h"
#include "Utilities/TelemetryExchange.h"
#include "Voices/FileRenderer.h"
#include "Voices/LiveNatural.h"
#include "Voices/VoiceLibrary.h"
#include "Voices/VoiceMaker.h"

namespace zygote
{
/** ZYGOTE VOICE audio processor (JUCE side). All signal processing lives in the JUCE-independent zygote_voice_dsp library; this class
    adapts host callbacks, buses, parameters, state, presets, voices and the data that the editor displays.

    Layouts: mono -> mono, stereo -> stereo, mono -> stereo. */
class ZygoteVoiceProcessor final : public juce::AudioProcessor, private juce::Timer
{
public:
    ZygoteVoiceProcessor();
    ~ZygoteVoiceProcessor() override;

    void prepareToPlay (double sampleRate, int maximumExpectedSamplesPerBlock) override;
    void releaseResources() override {}
    void reset() override;
    void processBlock (juce::AudioBuffer<float>&, juce::MidiBuffer&) override;
    using AudioProcessor::processBlock;

    bool hasEditor() const override { return true; }
    juce::AudioProcessorEditor* createEditor() override;
    const juce::String getName() const override { return "ZYGOTE VOICE"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    bool isMidiEffect() const override { return false; }
    double getTailLengthSeconds() const override { return 0.0; }

    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram (int) override {}
    const juce::String getProgramName (int) override { return {}; }
    void changeProgramName (int, const juce::String&) override {}

    void getStateInformation (juce::MemoryBlock& destData) override;
    void setStateInformation (const void* data, int sizeInBytes) override;
    juce::AudioProcessorParameter* getBypassParameter() const override { return bypassParameter; }

    juce::AudioProcessorValueTreeState& getValueTreeState() noexcept { return state; }
    presets::PresetManager& getPresetManager();
    EditHistory& getEditHistory() noexcept { return history; }
    [[nodiscard]] const networks::NetworkStore& getNetworks() const noexcept { return *nets; }
    networks::LargeStore& getLargeStore() noexcept { return *large; }
    [[nodiscard]] voice::ParamSet readSettings() const;

    // ---- voices (message thread) ----
    struct Chosen
    {
        juce::String id, name;
        juce::String problem; // why the voice of a session is not at work
    };
    [[nodiscard]] const Chosen& getVoice (voice::VoiceEngine::Slot s) const noexcept { return chosen[(std::size_t) s]; }
    /** Empty id: no voice. A voice that was fitted to other networks is fitted again in the background. */
    void chooseVoice (voice::VoiceEngine::Slot s, const juce::String& id);
    voices::VoiceLibrary& getLibrary() noexcept { return library; }
    voices::VoiceMaker& getMaker() noexcept { return maker; }
    voices::FileRenderer& getRenderer() noexcept { return renderer; }
    /** What is said in the file that is to be converted, for the restoration. Saved with the session. */
    voices::SpokenText& getSpokenText() noexcept { return spoken; }
    /** Engine voice of a slot, for the file renderer. */
    [[nodiscard]] std::shared_ptr<const voice::VoiceSet> getVoiceSet (voice::VoiceEngine::Slot s) const { return sets[(std::size_t) s]; }

    // ---- a voice of RVC or Applio, live (Quality: RVC) and for files ----
    /** The one of this instance; nobody: none is chosen, or it is not on this computer. */
    [[nodiscard]] std::optional<networks::LargeStore::Voice> getRvcVoice() const { return large->findVoice (rvcVoice); }
    [[nodiscard]] const juce::String& getRvcVoiceId() const noexcept { return rvcVoice; }
    /** What a session called it that this computer does not know. */
    [[nodiscard]] const juce::String& getRvcVoiceName() const noexcept { return rvcName; }
    void chooseRvcVoice (const juce::String& id);
    [[nodiscard]] bool wantsRvc() const noexcept { return naturalChosen && rvcChosen; }

    // ---- the natural engine on the live signal, or that voice in its place ----
    /** It is chosen (Quality) and there is something for it to do. */
    [[nodiscard]] bool wantsNatural() const noexcept { return naturalChosen; }
    /** How far it is; why it cannot work, although it is chosen, says the problem. */
    [[nodiscard]] voices::LiveNatural::State getNaturalState() const;
    /** His usual pitch as the natural engine has learnt it, Hz; 0: not yet. */
    [[nodiscard]] double usualPitch() noexcept { return natural.getTalk().his[0].load() > 0.0f ? (double) natural.getTalk().his[10].load() : 0.0; }

    /** Semitones from the performer to the voice, as the natural engine moves him now. */
    [[nodiscard]] double movedBy() noexcept { return rvcChosen ? natural.getRvcTalk().moved.load() : natural.getTalk().moved.load(); }

    // ---- what is normal for the source ----
    [[nodiscard]] bool hasProfile() const noexcept { return profileKnown[(std::size_t) restored]; }
    [[nodiscard]] const voice::KnownSource& getProfile() const noexcept { return profile[(std::size_t) restored]; }
    /** Forgets the profile; it is learnt again from the next seconds of voice. */
    void learnProfileAgain();

    // ---- recording a reference from the input ----
    void startCapture();
    void stopCapture();
    [[nodiscard]] bool isCapturing() const noexcept { return capturing.load(); }
    [[nodiscard]] double capturedSeconds() const noexcept { return captureRate > 0.0 ? (double) captured.load() / captureRate : 0.0; }
    /** What was recorded; empties the recorder. */
    [[nodiscard]] juce::AudioBuffer<float> takeCapture (double& rate);

    // ---- displays ----
    bool readTelemetry (voice::VoiceEngine::Telemetry& out) noexcept { return telemetry.read (out); }
    /** Mono input and output at full rate. The output lags by the latency of the telemetry. */
    int readAudio (float* input, float* output, int maxSamples) noexcept;
    static constexpr int kAudioCapacity = 65536;
    void setDisplayWanted (bool wanted) noexcept { displayWanted.store (wanted, std::memory_order_relaxed); }
    [[nodiscard]] double getEngineSampleRate() const noexcept { return engine.sampleRate(); }
    /** What the timer does fifteen times in a second; for tests, which have no timer. */
    void tick();
    /** Something about voices has changed (choice, library, progress): the editor looks again. */
    [[nodiscard]] int getVoiceGeneration() const noexcept { return voiceGeneration; }

protected:
    bool isBusesLayoutSupported (const BusesLayout& layouts) const override;

private:
    void timerCallback() override { tick(); }
    /** The engine that is at work, and how one passes into the other. */
    void process (float* const* io, int channels, int n) noexcept;
    void loadVoice (voice::VoiceEngine::Slot s);
    /** Asks the natural engine for what the settings say now. */
    void updateNatural();
    [[nodiscard]] std::optional<voices::LiveNatural::Wish> wishForRvc (const voice::ParamSet& p, const networks::LargeStore::Voice& v, juce::String& problem);

    juce::AudioProcessorValueTreeState state;
    EditHistory history;
    params::ParameterReader reader;
    juce::SharedResourcePointer<networks::NetworkStore> nets;
    juce::SharedResourcePointer<networks::LargeStore> large;
    voice::VoiceEngine engine;
    voice::ParamSet current;
    juce::AudioParameterBool* bypassParameter = nullptr;
    std::unique_ptr<presets::PresetManager> presetManager;
    std::atomic<int> engineLatency { 0 };

    voices::VoiceLibrary library;
    voices::VoiceMaker maker;
    voices::FileRenderer renderer;
    voices::SpokenText spoken;
    voices::LiveNatural natural;
    bool naturalChosen = false, rvcChosen = false;
    juce::String rvcVoice, rvcName; // of its folder; and of itself
    juce::String naturalProblem; // before it is even asked
    int naturalTick = 0;
    std::atomic<bool> lightMute { false };          // the light engine cannot do what the natural one shall: until that is ready there is silence, not the original voice
    std::array<voice::SampleDelay, 2> behind;       // the light engine as late as the natural one will be, so that the host is told once
    std::array<int, 2> behindFade {};
    int behindBefore = 0;
    juce::AudioBuffer<float> beside;                // the natural engine's sound while one passes into the other
    float blend = 0.0f, lightGain = 1.0f;           // 1: the natural engine is heard; of the light one
    bool lightRests = false, promised = false;      // the host reckons with the natural engine's latency, and it stays so to the end of a file even if that engine fails
    voice::VoiceEngine::Telemetry naturalSeen;

    std::array<Chosen, (std::size_t) voice::VoiceEngine::kSlots> chosen;
    std::array<std::shared_ptr<const voice::VoiceSet>, (std::size_t) voice::VoiceEngine::kSlots> sets;
    int voiceGeneration = 0;
    juce::String refitting;

    // One of the recording and one of the restored voice: they have different normals.
    std::array<bool, 2> profileKnown {};
    std::array<voice::KnownSource, 2> profile;
    int restored = 0; // the one in use
    std::atomic<float> learntSeconds { 0.0f };
    TripleBuffer<voice::KnownSource> learntOut;
    int waitAfterRelearn = 0;

    juce::AudioBuffer<float> capture;
    double captureRate = 0.0;
    std::atomic<bool> capturing { false };
    std::atomic<int> captured { 0 };

    TripleBuffer<voice::VoiceEngine::Telemetry> telemetry;
    std::atomic<bool> displayWanted { false };
    std::vector<float> monoInput;
    juce::AbstractFifo audioFifo { kAudioCapacity };
    std::vector<float> audioIn, audioOut;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (ZygoteVoiceProcessor)
};
} // namespace zygote
