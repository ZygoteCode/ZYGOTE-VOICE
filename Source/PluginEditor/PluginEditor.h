#pragma once

#include "UI/Controls.h"
#include "UI/Displays.h"
#include "UI/Pages.h"
#include "UI/PresetBar.h"
#include "UI/RvcPage.h"
#include "UI/VoiceBrowser.h"
#include "UI/ZygoteLookAndFeel.h"

namespace zygote
{
class ZygoteVoiceProcessor;

/** The interface: header with presets and comparison, source and target in one line, a page that can be switched, and all controls
    in four groups below. */
class ZygoteVoiceEditor final : public juce::AudioProcessorEditor, public juce::DragAndDropContainer, private juce::Timer
{
public:
    enum class View
    {
        Voices = 0,
        Restore,
        Performance,
        Spectrogram,
        Chain,
        File,
        Rvc,
        Networks,
        Count
    };

    explicit ZygoteVoiceEditor (ZygoteVoiceProcessor& p);
    ~ZygoteVoiceEditor() override;

    void paint (juce::Graphics&) override;
    void resized() override;
    bool keyPressed (const juce::KeyPress&) override;
    void showView (View v);
    /** One refresh of displays and meters (timer; also called by the snapshot tool). */
    void refreshFromProcessor();
    ui::VoiceBrowser& getBrowser() noexcept { return browser; }
    ui::RvcView& getRvc() noexcept { return rvc; }
    ui::FileView& getFiles() noexcept { return file; }

private:
    void timerCallback() override { refreshFromProcessor(); }
    void refreshHistoryButtons();
    void refreshVoices();

    ZygoteVoiceProcessor& processor;
    ui::ZygoteLookAndFeel lookAndFeel;
    juce::TooltipWindow tooltips { this, 600 };
    ui::SignalFeed feed;

    ui::PresetBar presetBar;
    juce::TextButton undoButton { "UNDO" }, redoButton { "REDO" }, slotA { "A" }, slotB { "B" }, copySlot { "A>B" };
    ui::ChoiceBox quality, material, monitor;
    ui::Toggle match, bypass;
    ui::Knob input, output, mix;
    ui::LevelMeter inMeter { "IN" }, outMeter { "OUT" };
    juce::TextButton targetButton, profileButton { "LEARN AGAIN" };

    std::array<juce::TextButton, (std::size_t) View::Count> tabs;
    ui::VoiceBrowser browser;
    ui::RestoreView restore;
    ui::PerformanceView performance { feed };
    ui::SpectrogramView spectrogram { feed };
    ui::ChainView chain;
    ui::FileView file;
    ui::RvcView rvc;
    ui::NetworksView networks;
    View view = View::Voices;

    struct Group
    {
        voice::Section section;
        juce::String title;
        std::vector<std::unique_ptr<juce::Component>> controls;
        std::vector<voice::Param> parameters; // of these
        juce::Rectangle<int> area;
    };
    std::vector<Group> groups;
    juce::Rectangle<int> displayArea, stripArea, voiceArea;
    juce::String stripLeft, stripRight, sourceText;
    bool natural = false, theirs = false; // the natural engine is chosen, or a voice of RVC: what it does not use is faint
    juce::String rvcShown;
    int historyCount = -1, slowTick = 0, voiceGeneration = -1;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (ZygoteVoiceEditor)
};
} // namespace zygote
