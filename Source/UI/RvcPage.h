#pragma once

#include "Networks/LargeStore.h"
#include "PluginProcessor/PluginProcessor.h"
#include "UI/Controls.h"
#include "UI/Theme.h"

namespace zygote::ui
{
/** Voices that somebody has trained with RVC or Applio: the list of them, the networks that they need, and every setting that Applio has for them, for live and for files each on its own. */
class RvcView final : public juce::Component, public juce::FileDragAndDropTarget, private juce::ChangeListener
{
public:
    explicit RvcView (ZygoteVoiceProcessor& p);
    ~RvcView() override;
    void resized() override;
    void paint (juce::Graphics&) override;
    void refresh();
    bool isInterestedInFileDrag (const juce::StringArray& files) override;
    void filesDropped (const juce::StringArray& files, int, int) override;
    /** Those for files, or those for live. */
    void showSettings (bool files);
    /** Somebody wants to convert files with the voice. */
    std::function<void()> onFiles;

private:
    void changeListenerCallback (juce::ChangeBroadcaster*) override;
    void listVoices();
    void listNetworks();
    void add (const juce::File& f);
    void setAll (bool files, bool toDefaults);
    [[nodiscard]] std::vector<int> lacking() const;
    [[nodiscard]] juce::String describe (int item) const;

    ZygoteVoiceProcessor& processor;
    networks::LargeStore& store;
    std::unique_ptr<juce::FileChooser> chooser;

    juce::ComboBox voice, network;
    juce::TextButton addVoice, addIndex, dropVoice { "REMOVE" }, useLive { "USE LIVE" }, useFiles { "CONVERT FILES..." };
    juce::TextButton loadNeeded, load, page { "PAGE" }, own { "FROM FILE..." };
    juce::TextButton live { "LIVE" }, files { "FILES" }, defaults { "APPLIO'S DEFAULTS" };
    juce::Rectangle<int> voiceText, networkText, status, voicePanel, networkPanel, settingsPanel;

    struct Cell
    {
        std::unique_ptr<juce::Component> control;
        bool forFiles = false;
        int row = 0, column = 0;
    };
    std::vector<Cell> cells;
    bool showsFiles = false;
    bool mayUse = false;      // the question whether the voice may be used is on the page
    int asking = -2;          // the network whose download waits for a yes; kNeeded: all that are needed
    static constexpr int kNeeded = 1000;
    juce::File waiting;       // dropped before the question was answered
    juce::String message, statusText;
    bool wrong = false;
};
} // namespace zygote::ui
