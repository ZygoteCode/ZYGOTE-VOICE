#pragma once

#include "Networks/LargeStore.h"
#include "PluginProcessor/PluginProcessor.h"
#include "UI/Controls.h"
#include "UI/SignalFeed.h"
#include "UI/Theme.h"

namespace zygote::ui
{
/** The path of the signal: every stage with its state, its share of the latency and what it hands on. */
class ChainView final : public juce::Component, public juce::SettableTooltipClient
{
public:
    ChainView (ZygoteVoiceProcessor& p, const SignalFeed& f);
    void paint (juce::Graphics&) override;

private:
    ZygoteVoiceProcessor& processor;
    const SignalFeed& feed;
};

/** The restoration: its settings, and what it does to the recording at the moment. */
class RestoreView final : public juce::Component
{
public:
    RestoreView (ZygoteVoiceProcessor& p, const SignalFeed& f);
    void resized() override;
    void paint (juce::Graphics&) override;

private:
    ZygoteVoiceProcessor& processor;
    const SignalFeed& feed;
    LatchButton on, same;
    Knob amount, lost, enhance;
    juce::Rectangle<int> picture, words;
};

/** Offline render of a sound file in High quality, with the light or the large engine, and the big networks that the large one needs. */
class FileView final : public juce::Component, public juce::FileDragAndDropTarget, private juce::ChangeListener
{
public:
    explicit FileView (ZygoteVoiceProcessor& p);
    ~FileView() override;
    void resized() override;
    void paint (juce::Graphics&) override;
    void refresh();
    bool isInterestedInFileDrag (const juce::StringArray& files) override;
    void filesDropped (const juce::StringArray& files, int, int) override;
    void mouseDrag (const juce::MouseEvent&) override;
    /** Somebody wants to choose a voice of RVC or change what it does. */
    std::function<void()> onRvc;
    /** Another page has chosen the engine. */
    void followEngine();

private:
    void choose();
    void start (bool onlyWords = false);
    bool startOne (bool onlyWords);
    void finished (const juce::Result& r, const juce::File& f);
    void choosePlace();
    [[nodiscard]] juce::String nameOfInputs() const;
    void changeListenerCallback (juce::ChangeBroadcaster*) override;
    void askOrLoad (int item);
    [[nodiscard]] juce::String expectation() const;
    ZygoteVoiceProcessor& processor;
    networks::LargeStore& store;
    juce::TextButton chooseButton { "CHOOSE FILES..." }, startButton { "CONVERT" }, showButton { "SHOW RESULT" }, place, rvcButton { "OPEN THE RVC PAGE" };
    juce::ComboBox engine, device, kind;
    struct Row // of a big network
    {
        juce::TextButton load, own { "FROM FILE..." }, page { "PAGE" };
        juce::Rectangle<float> area;
    };
    std::vector<std::unique_ptr<Row>> rows;
    static constexpr int kEverything = 1000;
    int asking = -1; // the network whose download is waiting for a yes, or all that are missing
    juce::TextButton everything;
    // What is said in the file, for the restoration.
    juce::TextEditor said;
    juce::ComboBox tongue;
    juce::TextButton readButton { "READ THE WORDS" }, rightButton { "ALL RIGHT" };
    juce::Rectangle<float> saidArea;
    bool filling = false, wordsShown = false;
    /** The restoration is on, and the engine reads what is said. */
    [[nodiscard]] bool wantsWords() const;
    void showWords();
    double inputSeconds = 0.0;
    std::unique_ptr<juce::FileChooser> chooser;
    std::vector<juce::File> inputs; // one after the other
    std::size_t at = 0;             // the one at hand
    juce::File input, output;       // the first one, whose words may be known; the last result
    juce::StringArray outputs, failures;
    juce::String message;
    bool wrong = false, dragging = false;
};

/** Which networks are in this build. */
class NetworksView final : public juce::Component
{
public:
    explicit NetworksView (ZygoteVoiceProcessor& p);
    void resized() override { text.setBounds (getLocalBounds().reduced (12, 10)); }

private:
    juce::TextEditor text;
};
} // namespace zygote::ui
