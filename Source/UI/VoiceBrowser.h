#pragma once

#include "PluginProcessor/PluginProcessor.h"
#include "UI/Theme.h"

namespace zygote::ui
{
/** Library of voices: list with search, card of the selected voice, and the form in which a new voice is made. */
class VoiceBrowser final : public juce::Component, private juce::ListBoxModel
{
public:
    explicit VoiceBrowser (ZygoteVoiceProcessor& p);
    ~VoiceBrowser() override;

    void resized() override;
    void paint (juce::Graphics&) override;
    /** Called some times per second. */
    void refresh();
    /** Opens the form (also from the target slots). */
    void openForm (bool open);
    void select (const juce::String& id);

private:
    int getNumRows() override { return (int) shown.size(); }
    void paintListBoxItem (int row, juce::Graphics&, int width, int height, bool selected) override;
    void selectedRowsChanged (int row) override;
    void listBoxItemDoubleClicked (int row, const juce::MouseEvent&) override;
    juce::String getTooltipForRow (int row) override;

    void rebuild();
    void buildCard();
    void addFiles();
    void record();
    void make();
    void more();
    void tell (const juce::String& text, bool wrong);
    [[nodiscard]] const voices::VoiceLibrary::Entry* current() const;

    ZygoteVoiceProcessor& processor;
    juce::TextEditor search;
    juce::ListBox list { "Voices", nullptr };
    std::vector<juce::String> shown;
    juce::String selected;
    juce::TextButton newButton { "NEW VOICE" }, importButton { "IMPORT" }, useA { "TARGET A" }, useB { "TARGET B" }, useSecond { "SECOND LANE" }, moreButton { "..." };
    juce::TextEditor card;

    // the form
    bool form = false;
    juce::TextEditor name, person, reason;
    juce::ToggleButton promise;
    juce::TextButton filesButton { "ADD RECORDINGS..." }, recordButton { "RECORD FROM INPUT" }, makeButton { "MAKE THE VOICE" }, closeButton { "CLOSE" };
    juce::Label formText;
    std::vector<juce::File> files;
    double recorded = 0.0;
    std::unique_ptr<juce::FileChooser> chooser;
    juce::String message;
    bool messageWrong = false, wasBusy = false;
    int generation = -1;
};
} // namespace zygote::ui
