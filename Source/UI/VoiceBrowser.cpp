#include "UI/VoiceBrowser.h"

namespace zygote::ui
{
using Slot = voice::VoiceEngine::Slot;

namespace
{
constexpr const char* kSoundFiles = "*.wav;*.aif;*.aiff;*.flac;*.ogg;*.mp3";

/** What the ear would name first, from the measurements of both references. */
juce::String compare (const voices::VoiceFile& a, const voices::VoiceFile& b)
{
    const auto d = a.report.distanceTo (b.report);
    const double steps = a.report.medianHz > 0.0 && b.report.medianHz > 0.0 ? 12.0 * std::log2 (a.report.medianHz / b.report.medianHz) : 0.0;
    double bright[2] {}, breath[2] {};
    const voices::VoiceFile* both[] { &a, &b };
    for (int k = 0; k < 2; ++k)
        for (int i = 0; i < voice::kBands; ++i)
        {
            const double hz = voice::bandAxis().centre[(std::size_t) i];
            const auto& c = both[k]->report.colour;
            if (hz > 300.0 && hz < 1200.0)
                bright[k] -= c[(std::size_t) i] / 18.0;
            if (hz > 2500.0 && hz < 6000.0)
                bright[k] += c[(std::size_t) i] / 16.0;
            if (hz > 500.0 && hz < 4000.0)
                breath[k] += (c[(std::size_t) i + (std::size_t) voice::kBands] - c[(std::size_t) i]) / 32.0;
        }
    const auto more = [] (double x, const char* up, const char* down) { return juce::String (std::abs (x), 1) + (x >= 0.0 ? juce::String (" ") + up : juce::String (" ") + down); };
    juce::String s;
    s << "Compared with " << b.name << "\n";
    s << "Pitch: " << more (steps, "semitones higher", "semitones lower") << "\n";
    s << "Mean colour: " << juce::String (d[0], 1) << " dB apart in the partials, " << juce::String (d[1], 1) << " dB in the breath\n";
    s << "Balance: " << more (bright[0] - bright[1], "dB brighter", "dB darker") << ", " << more (breath[0] - breath[1], "dB more breath", "dB less breath") << "\n";
    return s;
}

juce::String describe (const voices::VoiceFile& v)
{
    const auto& r = v.report;
    juce::String s;
    s << v.name << "\n\n";
    s << "Kind: " << v.kind << "\n";
    s << "Voice in the reference: " << juce::String (r.seconds, r.seconds < 100.0 ? 1 : 0) << " s (" << juce::String (r.voicedSeconds, r.voicedSeconds < 100.0 ? 1 : 0) << " s voiced)\n";
    s << "Pitch: " << hertz (r.lowestHz) << " to " << hertz (r.highestHz) << " (" << noteName (r.lowestHz) << " to " << noteName (r.highestHz) << "), usually " << hertz (r.medianHz) << "\n";
    s << "Low / middle / high third: " << juce::roundToInt (100.0 * r.registers[0]) << " / " << juce::roundToInt (100.0 * r.registers[1]) << " / " << juce::roundToInt (100.0 * r.registers[2]) << " %\n";
    s << "Held notes: " << juce::roundToInt (100.0 * r.held) << " % of the voice\n";
    s << "Bandwidth: " << juce::String (r.bandwidthHz / 1000.0, 1) << " kHz, background " << juce::roundToInt (r.noiseDb) << " dB under the voice\n\n";
    if (r.fit.measured)
        s << "Test on sentences that were kept back: error " << juce::String (r.fit.heldOut, 1) << " dB per band (a common voice: " << juce::String (r.fit.common, 1) << " dB)\n\n";
    for (const auto& a : r.advice)
        s << "- " << a << "\n";
    s << "\nUse confirmed on " << v.consent.date.substring (0, 10) << "\n";
    if (v.consent.person.isNotEmpty())
        s << "Voice of: " << v.consent.person << "\n";
    if (v.consent.reason.isNotEmpty())
        s << "Permission: " << v.consent.reason << "\n";
    if (! v.tags.isEmpty())
        s << "Tags: " << v.tags.joinIntoString (", ") << "\n";
    if (v.notes.isNotEmpty())
        s << "Notes: " << v.notes << "\n";
    s << "\nMade on " << v.created.substring (0, 10) << " from " << (int) v.recordings.size() << (v.recordings.size() == 1 ? " recording" : " recordings") << ". Everything stays on this computer.";
    return s;
}
} // namespace

VoiceBrowser::VoiceBrowser (ZygoteVoiceProcessor& p) : processor (p)
{
    setTitle ("Voices");
    search.setTextToShowWhenEmpty ("Search name, tag, note", colours::textMuted);
    search.onTextChange = [this] { rebuild(); };
    list.setModel (this);
    list.setRowHeight (38);
    list.setColour (juce::ListBox::backgroundColourId, colours::background.withAlpha (0.5f));
    card.setMultiLine (true, true);
    card.setReadOnly (true);
    card.setCaretVisible (false);
    card.setFont (font (13.5f));
    card.setColour (juce::TextEditor::backgroundColourId, colours::background.withAlpha (0.5f));
    newButton.setTooltip ("Make a voice from recordings: one of ten seconds is enough, some minutes are better.");
    importButton.setTooltip ("Add a .zvoice file to the library.");
    useA.setTooltip ("The voice to convert to.");
    useB.setTooltip ("Second voice for Voice Blend.");
    useSecond.setTooltip ("Voice of the second lane. Without one it uses target A.");
    if (! processor.getNetworks().ready())
        useA.setButtonText ("USE THIS VOICE");
    moreButton.setTooltip ("Rename, tags, export, delete.");
    newButton.onClick = [this] { openForm (! form); };
    importButton.onClick = [this] {
        chooser = std::make_unique<juce::FileChooser> ("Import a voice", juce::File(), "*.zvoice");
        chooser->launchAsync (juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles, [this] (const juce::FileChooser& c) {
            if (c.getResult() == juce::File())
                return;
            const auto r = processor.getLibrary().import (c.getResult());
            tell (r.wasOk() ? "Imported " + c.getResult().getFileNameWithoutExtension() + "." : r.getErrorMessage(), r.failed());
            rebuild();
        });
    };
    useA.onClick = [this] { processor.chooseVoice (Slot::TargetA, processor.getVoice (Slot::TargetA).id == selected ? juce::String() : selected); };
    useB.onClick = [this] { processor.chooseVoice (Slot::TargetB, processor.getVoice (Slot::TargetB).id == selected ? juce::String() : selected); };
    useSecond.onClick = [this] { processor.chooseVoice (Slot::Second, processor.getVoice (Slot::Second).id == selected ? juce::String() : selected); };
    moreButton.onClick = [this] { more(); };
    for (auto* b : { &useA, &useB, &useSecond })
        b->setColour (juce::TextButton::buttonOnColourId, colourOf (voice::Section::Identity).withAlpha (0.6f));

    name.setTextToShowWhenEmpty ("Name of the voice", colours::textMuted);
    person.setTextToShowWhenEmpty ("Whose voice it is (optional)", colours::textMuted);
    reason.setTextToShowWhenEmpty ("Why you may use it (optional)", colours::textMuted);
    promise.setButtonText ("I may use this voice.");
    filesButton.onClick = [this] { addFiles(); };
    recordButton.onClick = [this] { record(); };
    recordButton.setTooltip ("Records what arrives at the plug-in, up to five minutes.");
    makeButton.onClick = [this] { make(); };
    makeButton.setColour (juce::TextButton::buttonColourId, colourOf (voice::Section::Identity).withAlpha (0.45f));
    closeButton.onClick = [this] { openForm (false); };
    formText.setJustificationType (juce::Justification::topLeft);
    formText.setFont (font (13.0f));
    formText.setColour (juce::Label::textColourId, colours::textSecondary);
    for (juce::Component* c : std::initializer_list<juce::Component*> { &search, &list, &newButton, &importButton, &card, &useA, &useB, &useSecond, &moreButton })
        addAndMakeVisible (c);
    for (juce::Component* c : std::initializer_list<juce::Component*> { &name, &person, &reason, &promise, &filesButton, &recordButton, &makeButton, &closeButton, &formText })
        addChildComponent (c);
    processor.getLibrary().refresh();
    rebuild();
}

VoiceBrowser::~VoiceBrowser() { list.setModel (nullptr); }

void VoiceBrowser::tell (const juce::String& text, bool wrong)
{
    message = text;
    messageWrong = wrong;
    repaint();
}

const voices::VoiceLibrary::Entry* VoiceBrowser::current() const { return processor.getLibrary().find (selected); }

void VoiceBrowser::rebuild()
{
    shown.clear();
    const auto q = search.getText().trim();
    for (const auto& e : processor.getLibrary().voices())
        if (q.isEmpty() || e.header.name.containsIgnoreCase (q) || e.header.notes.containsIgnoreCase (q) || e.header.tags.joinIntoString (" ").containsIgnoreCase (q))
            shown.push_back (e.header.id);
    list.updateContent();
    const auto it = std::find (shown.begin(), shown.end(), selected);
    if (it != shown.end())
        list.selectRow ((int) (it - shown.begin()), true);
    else if (! shown.empty() && current() == nullptr)
        list.selectRow (0);
    buildCard();
    list.repaint();
}

void VoiceBrowser::select (const juce::String& id)
{
    selected = id;
    rebuild();
}

void VoiceBrowser::buildCard()
{
    const auto* e = current();
    if (e != nullptr)
    {
        auto text = describe (e->header);
        const auto* target = processor.getLibrary().find (processor.getVoice (Slot::TargetA).id);
        if (target != nullptr && target != e)
            text << "\n\n" << compare (e->header, target->header);
        card.setText (text, false);
    }
    else if (processor.getLibrary().voices().empty())
        card.setText ("No voices yet.\n\nNEW VOICE makes one from recordings: ten seconds of clean voice are enough to begin, one to three minutes tell more. "
                      "The recordings and the voice stay on this computer.", false);
    else
        card.clear();
    for (auto* b : { &useA, &useB, &useSecond, &moreButton })
        b->setEnabled (e != nullptr);
    useA.setToggleState (e != nullptr && processor.getVoice (Slot::TargetA).id == selected, juce::dontSendNotification);
    useB.setToggleState (e != nullptr && processor.getVoice (Slot::TargetB).id == selected, juce::dontSendNotification);
    useSecond.setToggleState (e != nullptr && processor.getVoice (Slot::Second).id == selected, juce::dontSendNotification);
}

void VoiceBrowser::selectedRowsChanged (int row)
{
    if (juce::isPositiveAndBelow (row, (int) shown.size()))
        selected = shown[(std::size_t) row];
    buildCard();
}

void VoiceBrowser::listBoxItemDoubleClicked (int row, const juce::MouseEvent&)
{
    if (juce::isPositiveAndBelow (row, (int) shown.size()))
        processor.chooseVoice (Slot::TargetA, shown[(std::size_t) row]);
}

juce::String VoiceBrowser::getTooltipForRow (int) { return "Double-click to convert to this voice."; }

void VoiceBrowser::paintListBoxItem (int row, juce::Graphics& g, int width, int height, bool isSelected)
{
    if (! juce::isPositiveAndBelow (row, (int) shown.size()))
        return;
    const auto* e = processor.getLibrary().find (shown[(std::size_t) row]);
    if (e == nullptr)
        return;
    auto r = juce::Rectangle<int> (width, height).reduced (4, 2);
    if (isSelected)
    {
        g.setColour (colours::panelRaised.brighter (0.12f));
        g.fillRoundedRectangle (r.toFloat(), 4.0f);
    }
    r.reduce (8, 2);
    juce::StringArray places;
    if (processor.getVoice (Slot::TargetA).id == e->header.id)
        places.add ("A");
    if (processor.getVoice (Slot::TargetB).id == e->header.id)
        places.add ("B");
    if (processor.getVoice (Slot::Second).id == e->header.id)
        places.add ("2");
    g.setColour (colourOf (voice::Section::Identity));
    g.setFont (font (12.0f, true));
    g.drawText (places.joinIntoString (" "), r.removeFromRight (34), juce::Justification::centredRight);
    g.setColour (colours::textPrimary);
    g.setFont (font (14.0f, true));
    g.drawText (e->header.name, r.removeFromTop (r.getHeight() / 2 + 2), juce::Justification::centredLeft, true);
    g.setColour (colours::textMuted);
    g.setFont (font (11.0f));
    const auto& p = e->header.report;
    g.drawText (e->header.kind + ", " + juce::String (juce::roundToInt (p.seconds)) + " s, " + noteName (p.lowestHz) + " - " + noteName (p.highestHz), r, juce::Justification::centredLeft, true);
}

void VoiceBrowser::openForm (bool open)
{
    form = open;
    for (juce::Component* c : std::initializer_list<juce::Component*> { &name, &person, &reason, &promise, &filesButton, &recordButton, &makeButton, &closeButton, &formText })
        c->setVisible (open);
    for (juce::Component* c : std::initializer_list<juce::Component*> { &card, &useA, &useB, &useSecond, &moreButton })
        c->setVisible (! open);
    newButton.setToggleState (open, juce::dontSendNotification);
    resized();
    repaint();
}

void VoiceBrowser::addFiles()
{
    chooser = std::make_unique<juce::FileChooser> ("Recordings of one voice", juce::File(), kSoundFiles);
    chooser->launchAsync (juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles | juce::FileBrowserComponent::canSelectMultipleItems, [this] (const juce::FileChooser& c) {
        for (const auto& f : c.getResults())
            files.push_back (f);
        if (name.isEmpty() && ! files.empty())
            name.setText (files.front().getFileNameWithoutExtension());
        refresh();
    });
}

void VoiceBrowser::record()
{
    if (processor.isCapturing())
    {
        processor.stopCapture();
        recorded = processor.capturedSeconds();
    }
    else
    {
        recorded = 0.0;
        processor.startCapture();
    }
    refresh();
}

void VoiceBrowser::make()
{
    if (processor.getMaker().isBusy())
    {
        processor.getMaker().cancel();
        return;
    }
    voices::VoiceMaker::Order o;
    o.files = files;
    if (processor.isCapturing())
        record();
    o.voice.name = name.getText().trim();
    o.voice.consent.confirmed = promise.getToggleState();
    o.voice.consent.person = person.getText().trim();
    o.voice.consent.reason = reason.getText().trim();
    o.voice.consent.date = juce::Time::getCurrentTime().toISO8601 (true);
    if (o.voice.name.isEmpty())
        return tell ("The voice needs a name.", true);
    if (files.empty() && recorded <= 0.0)
        return tell ("Add recordings or record from the input first.", true);
    if (! o.voice.consent.valid())
        return tell ("Please confirm that you may use this voice.", true);
    if (recorded > 0.0)
        o.captured = processor.takeCapture (o.capturedRate);
    o.target = voices::VoiceLibrary::fileFor (o.voice.name);
    if (processor.getMaker().start (std::move (o)))
        tell ({}, false);
}

void VoiceBrowser::more()
{
    const auto* e = current();
    if (e == nullptr)
        return;
    juce::PopupMenu m;
    m.addItem (1, "Rename, tags and notes...");
    m.addItem (2, "Export with recordings...");
    m.addItem (3, "Export without recordings...");
    m.addItem (4, "Show in folder");
    m.addSeparator();
    m.addItem (5, "Delete for good...");
    const auto id = selected;
    m.showMenuAsync (juce::PopupMenu::Options().withTargetComponent (moreButton), [this, id] (int what) {
        auto& library = processor.getLibrary();
        const auto* v = library.find (id);
        if (v == nullptr || what == 0)
            return;
        if (what == 1)
        {
            auto* w = new juce::AlertWindow ("Voice", {}, juce::MessageBoxIconType::NoIcon, this);
            w->addTextEditor ("name", v->header.name, "Name");
            w->addTextEditor ("tags", v->header.tags.joinIntoString (", "), "Tags, separated by commas");
            w->addTextEditor ("notes", v->header.notes, "Notes");
            w->addButton ("OK", 1, juce::KeyPress (juce::KeyPress::returnKey));
            w->addButton ("Cancel", 0, juce::KeyPress (juce::KeyPress::escapeKey));
            w->enterModalState (true, juce::ModalCallbackFunction::create ([this, w, id] (int ok) {
                if (ok == 0)
                    return;
                juce::StringArray tags;
                tags.addTokens (w->getTextEditorContents ("tags"), ",", {});
                tags.trim();
                tags.removeEmptyStrings();
                const auto r = processor.getLibrary().rename (id, w->getTextEditorContents ("name"), tags, w->getTextEditorContents ("notes"));
                if (r.failed())
                    tell (r.getErrorMessage(), true);
                rebuild();
            }), true);
        }
        else if (what == 2 || what == 3)
        {
            chooser = std::make_unique<juce::FileChooser> ("Export the voice", juce::File::getSpecialLocation (juce::File::userDesktopDirectory).getChildFile (juce::File::createLegalFileName (v->header.name) + ".zvoice"), "*.zvoice");
            chooser->launchAsync (juce::FileBrowserComponent::saveMode | juce::FileBrowserComponent::canSelectFiles | juce::FileBrowserComponent::warnAboutOverwriting, [this, id, what] (const juce::FileChooser& c) {
                if (c.getResult() == juce::File())
                    return;
                const auto r = processor.getLibrary().exportTo (id, c.getResult(), what == 2);
                tell (r.wasOk() ? "Exported." : r.getErrorMessage(), r.failed());
            });
        }
        else if (what == 4)
            v->file.revealToUser();
        else
            juce::AlertWindow::showAsync (juce::MessageBoxOptions()
                                              .withIconType (juce::MessageBoxIconType::WarningIcon)
                                              .withTitle ("Delete " + v->header.name + "?")
                                              .withMessage ("The voice and its recordings are removed from this computer for good. Sessions that use it will play the original voice.")
                                              .withButton ("Delete", 1)
                                              .withButton ("Keep", 0)
                                              .withAssociatedComponent (this),
                                          [this, id] (int ok) {
                                              if (ok != 1)
                                                  return;
                                              for (int s = 0; s < voice::VoiceEngine::kSlots; ++s)
                                                  if (processor.getVoice ((Slot) s).id == id)
                                                      processor.chooseVoice ((Slot) s, {});
                                              const auto r = processor.getLibrary().destroy (id);
                                              tell (r.wasOk() ? "Deleted." : r.getErrorMessage(), r.failed());
                                              rebuild();
                                          });
    });
}

void VoiceBrowser::refresh()
{
    auto& maker = processor.getMaker();
    const bool busy = maker.isBusy();
    if (busy)
        tell (maker.getStage() + "   " + juce::String (juce::roundToInt (100.0 * maker.getProgress())) + " %", false);
    else if (wasBusy)
    {
        processor.getLibrary().refresh();
        const auto wanted = name.getText().trim();
        for (const auto& e : processor.getLibrary().voices())
            if (e.header.name == wanted)
                selected = e.header.id;
        const bool made = current() != nullptr && current()->header.name == wanted;
        tell (made ? "The voice is ready." : "The voice could not be made: is there enough clean voice in the recordings?", ! made);
        if (made)
        {
            files.clear();
            recorded = 0.0;
            if (processor.getVoice (Slot::TargetA).id.isEmpty())
                processor.chooseVoice (Slot::TargetA, selected);
            openForm (false);
        }
        rebuild();
    }
    wasBusy = busy;
    makeButton.setButtonText (busy ? "STOP" : "MAKE THE VOICE");
    recordButton.setButtonText (processor.isCapturing() ? "STOP  (" + juce::String (processor.capturedSeconds(), 1) + " s)" : "RECORD FROM INPUT");
    juce::String t;
    if (files.empty() && recorded <= 0.0 && ! processor.isCapturing())
        t = "Use clean recordings of one person: no music, no second voice, little room. Speech for speech, singing for singing, both for both.";
    else
    {
        for (std::size_t i = 0; i < files.size() && i < 6; ++i)
            t << files[i].getFileName() << "\n";
        if (files.size() > 6)
            t << "and " << (int) files.size() - 6 << " more\n";
        if (recorded > 0.0)
            t << juce::String (recorded, 1) << " s recorded from the input\n";
    }
    if (formText.getText() != t)
        formText.setText (t, juce::dontSendNotification);
    if (generation != processor.getVoiceGeneration())
    {
        generation = processor.getVoiceGeneration();
        rebuild();
    }
}

void VoiceBrowser::paint (juce::Graphics& g)
{
    auto r = getLocalBounds().reduced (12, 8);
    g.setFont (font (12.5f, true));
    g.setColour (messageWrong ? colours::warning : colours::good);
    g.drawText (message, r.removeFromBottom (18), juce::Justification::centredLeft, true);
}

void VoiceBrowser::resized()
{
    auto r = getLocalBounds().reduced (12, 8);
    r.removeFromBottom (22);
    auto left = r.removeFromLeft (juce::jlimit (230, 340, r.getWidth() / 3));
    r.removeFromLeft (12);
    auto top = left.removeFromTop (26);
    search.setBounds (top);
    left.removeFromTop (6);
    auto bottom = left.removeFromBottom (28);
    newButton.setBounds (bottom.removeFromLeft (bottom.getWidth() * 3 / 5).withTrimmedRight (6));
    importButton.setBounds (bottom);
    left.removeFromBottom (6);
    list.setBounds (left);
    if (form)
    {
        const auto row = [&r] (int h) {
            auto x = r.removeFromTop (h);
            r.removeFromTop (6);
            return x;
        };
        name.setBounds (row (26));
        auto a = row (26);
        person.setBounds (a.removeFromLeft (a.getWidth() / 2 - 4));
        a.removeFromLeft (8);
        reason.setBounds (a);
        promise.setBounds (row (24));
        auto b = row (28);
        filesButton.setBounds (b.removeFromLeft (b.getWidth() / 2 - 4));
        b.removeFromLeft (8);
        recordButton.setBounds (b);
        auto c = r.removeFromBottom (30);
        closeButton.setBounds (c.removeFromRight (90));
        c.removeFromRight (8);
        makeButton.setBounds (c);
        r.removeFromBottom (6);
        formText.setBounds (r);
        return;
    }
    auto b = r.removeFromBottom (28);
    moreButton.setBounds (b.removeFromRight (40));
    b.removeFromRight (6);
    if (! processor.getNetworks().ready()) // the natural engine has one voice at a time
    {
        useA.setBounds (b);
        r.removeFromBottom (8);
        card.setBounds (r);
        return;
    }
    const int w = b.getWidth() / 3;
    useA.setBounds (b.removeFromLeft (w).withTrimmedRight (6));
    useB.setBounds (b.removeFromLeft (w).withTrimmedRight (6));
    useSecond.setBounds (b);
    r.removeFromBottom (8);
    card.setBounds (r);
}
} // namespace zygote::ui
