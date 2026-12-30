#include "UI/RvcPage.h"

#include "Voices/LiveNatural.h"

namespace zygote::ui
{
using voice::Param;
using voice::Section;
using Store = networks::LargeStore;

namespace
{
juce::String megabytes (double bytes) { return juce::String (juce::roundToInt (bytes / 1.0e6)) + " MB"; }
} // namespace

RvcView::RvcView (ZygoteVoiceProcessor& p) : processor (p), store (p.getLargeStore())
{
    setTitle ("RVC");
    auto& s = p.getValueTreeState();
    const auto colour = colourOf (Section::Rvc);

    voice.setTooltip ("The voice of this instance of the plug-in, live and for files. It is saved with the session.");
    voice.setTextWhenNoChoicesAvailable ("no voice yet");
    voice.setTextWhenNothingSelected ("choose a voice");
    voice.setTitle ("Voice of RVC or Applio");
    voice.onChange = [this] {
        const auto all = store.voices();
        if (const int i = voice.getSelectedId() - 1; i >= 0 && i < (int) all.size())
            processor.chooseRvcVoice (all[(std::size_t) i].id);
        message.clear();
        refresh();
        repaint();
    };
    addVoice.setTooltip ("Adds a finished voice, a .pth of RVC version 1 or 2 or of Applio, at 24, 32, 40 or 48 kHz. An .index beside it comes along. It is read as numbers only: nothing in it is ever executed. You can also drop it here.");
    addVoice.onClick = [this] {
        if (store.addingVoice())
            return store.cancel();
        if (! std::exchange (mayUse, ! mayUse)) // the one question first
        {
            refresh();
            repaint();
            return;
        }
        if (const auto f = std::exchange (waiting, juce::File()); f != juce::File())
            return add (f);
        chooser = std::make_unique<juce::FileChooser> ("Voice of RVC or Applio", juce::File(), "*.pth");
        chooser->launchAsync (juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles, [this] (const juce::FileChooser& c) {
            if (c.getResult() != juce::File())
                add (c.getResult());
            refresh();
            repaint();
        });
    };
    addIndex.setTooltip ("The .index that belongs to the chosen voice. Search Feature Ratio says how far what is said moves towards the sounds in it.");
    addIndex.onClick = [this] {
        const auto v = processor.getRvcVoice();
        if (! v)
            return;
        const auto say = [this] (const juce::Result& r) {
            wrong = r.failed();
            message = r.getErrorMessage();
            refresh();
            repaint();
        };
        if (v->index().existsAsFile())
            return say (store.addIndex (v->id, {}));
        chooser = std::make_unique<juce::FileChooser> ("Index of this voice", juce::File(), "*.index");
        chooser->launchAsync (juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles, [this, say, id = v->id] (const juce::FileChooser& c) {
            if (c.getResult() != juce::File())
                say (store.addIndex (id, c.getResult()));
        });
    };
    dropVoice.setTooltip ("Removes the chosen voice from the list of this computer. Your own .pth is not touched.");
    dropVoice.onClick = [this] {
        const auto id = processor.getRvcVoiceId();
        processor.chooseRvcVoice ({}); // the live engine lets go of its files first
        juce::Timer::callAfterDelay (700, [safe = juce::Component::SafePointer<RvcView> (this), id] {
            if (safe != nullptr)
            {
                safe->store.removeVoice (id);
                safe->processor.chooseRvcVoice (safe->store.lastVoice());
            }
        });
    };
    useLive.setTooltip ("This voice speaks or sings while you do: sets Quality to RVC and switches the voice change on. Once more goes back to the natural engine.");
    useLive.setColour (juce::TextButton::buttonOnColourId, colours::good);
    useLive.setColour (juce::TextButton::textColourOnId, colours::background);
    useLive.onClick = [this] {
        const bool now = processor.readSettings().choice (Param::Quality) == (int) voice::Quality::Rvc;
        const auto set = [this] (Param q, float v) {
            if (auto* r = processor.getValueTreeState().getParameter (params::idOf (q)))
            {
                r->beginChangeGesture();
                r->setValueNotifyingHost (r->convertTo0to1 (v));
                r->endChangeGesture();
            }
        };
        set (Param::Quality, (float) (now ? voice::Quality::Natural : voice::Quality::Rvc));
        if (! now)
            set (Param::ConvertOn, 1.0f);
        refresh();
        repaint();
    };
    useFiles.setTooltip ("Opens the FILE page with this voice, to convert whole recordings with the settings under FILES.");
    useFiles.onClick = [this] {
        store.setEngine (Store::Rvc);
        if (onFiles)
            onFiles();
    };

    network.setTooltip ("Every network that these voices can work with. You need only those that your settings ask for.");
    network.setTitle ("Networks for voices of RVC");
    network.onChange = [this] {
        asking = -2;
        refresh();
        repaint();
    };
    load.onClick = [this] {
        const int i = network.getSelectedId() - 2;
        if (store.working() >= 0)
            return store.cancel();
        if (i < 0) // somebody's own
        {
            chooser = std::make_unique<juce::FileChooser> ("Your own HuBERT (pytorch_model.bin)", juce::File(), "*.bin;*.pt;*.pth");
            chooser->launchAsync (juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles, [this] (const juce::FileChooser& c) {
                if (c.getResult() != juce::File())
                    store.setCustomEmbedder (c.getResult());
            });
            return;
        }
        if (store.items()[(std::size_t) i].installed)
            store.remove (i);
        else if (std::exchange (asking, i) == i)
        {
            asking = -2;
            store.download (i);
        }
        refresh();
        repaint();
    };
    loadNeeded.setTooltip ("Loads what this voice and your settings, live and for files, still need. First you see what, from where, how much and under which licence.");
    loadNeeded.onClick = [this] {
        if (std::exchange (asking, kNeeded) == kNeeded)
        {
            asking = -2;
            store.downloadAll (lacking());
        }
        refresh();
        repaint();
    };
    page.setTooltip ("Opens the page of its authors in your browser.");
    page.onClick = [this] {
        if (const int i = network.getSelectedId() - 2; i >= 0)
            juce::URL (juce::String (store.items()[(std::size_t) i].recipe.page)).launchInDefaultBrowser();
    };
    own.setTooltip ("You have loaded the official file yourself: choose it here. Only the official file is accepted.");
    own.onClick = [this] {
        const int i = network.getSelectedId() - 2;
        if (i < 0)
            return;
        chooser = std::make_unique<juce::FileChooser> ("Official file " + juce::String (store.items()[(std::size_t) i].recipe.file), juce::File());
        chooser->launchAsync (juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles, [this, i] (const juce::FileChooser& c) {
            if (c.getResult() != juce::File())
                store.install (i, c.getResult());
        });
    };

    for (auto* b : { &live, &files })
    {
        b->setClickingTogglesState (true);
        b->setRadioGroupId (0x7ac1);
        b->setColour (juce::TextButton::buttonOnColourId, colour.withAlpha (0.6f));
    }
    live.setTooltip ("The settings for the live voice, with the defaults of Applio's Realtime page.");
    files.setTooltip ("The settings for whole files, with the defaults of Applio's Inference page.");
    live.onClick = [this] { showSettings (false); };
    files.onClick = [this] { showSettings (true); };
    defaults.setTooltip ("Puts all settings below back to what Applio begins with.");
    defaults.onClick = [this] { setAll (showsFiles, true); };
    for (auto* c : std::initializer_list<juce::Component*> { &voice, &addVoice, &addIndex, &dropVoice, &useLive, &useFiles, &network, &load, &page, &own, &live, &files, &defaults })
        addAndMakeVisible (c);
    addChildComponent (loadNeeded);

    const auto put = [&] (bool forFiles, int row, int column, std::unique_ptr<juce::Component> c) {
        addChildComponent (*c);
        cells.push_back ({ std::move (c), forFiles, row, column });
    };
    const auto knob = [&] (Param q, const char* name) { return std::make_unique<Knob> (s, q, colour, name); };
    const auto latch = [&] (Param q, const char* name) { return std::make_unique<LatchButton> (s, q, name, colour); };
    const auto list = [&] (Param q, const char* name) { return std::make_unique<ChoiceBox> (s, q, name); };
    put (false, 0, 0, knob (Param::RvcPitch, "Pitch"));
    put (false, 0, 1, knob (Param::RvcIndex, "Search Feature Ratio"));
    put (false, 0, 2, knob (Param::RvcEnvelope, "Volume Envelope"));
    put (false, 0, 3, knob (Param::RvcProtect, "Protect Consonants"));
    put (false, 0, 4, knob (Param::RvcSpeaker, "Speaker ID"));
    put (false, 1, 0, list (Param::RvcEar, "Pitch Algorithm"));
    put (false, 1, 1, list (Param::RvcEmbedder, "Embedder"));
    put (false, 1, 2, latch (Param::RvcAutotune, "AUTOTUNE"));
    put (false, 1, 3, knob (Param::RvcAutotuneAmount, "Autotune Strength"));
    put (false, 1, 4, latch (Param::RvcVad, "VOICE ONLY"));
    put (false, 2, 0, latch (Param::RvcProposed, "PROPOSED PITCH"));
    put (false, 2, 1, knob (Param::RvcProposedHz, "Proposed Threshold"));
    put (false, 2, 2, latch (Param::RvcFormant, "FORMANTS"));
    put (false, 2, 3, knob (Param::RvcQuefrency, "Formant Quefrency"));
    put (false, 2, 4, knob (Param::RvcTimbre, "Formant Timbre"));
    put (false, 3, 0, knob (Param::RvcChunk, "Chunk Size"));
    put (false, 3, 1, knob (Param::RvcCrossfade, "Crossfade Overlap"));
    put (false, 3, 2, knob (Param::RvcExtra, "Extra Conversion"));
    put (false, 3, 3, knob (Param::RvcSilence, "Silence Threshold"));
    put (true, 0, 0, knob (Param::RvcFilePitch, "Pitch"));
    put (true, 0, 1, knob (Param::RvcFileIndex, "Search Feature Ratio"));
    put (true, 0, 2, knob (Param::RvcFileEnvelope, "Volume Envelope"));
    put (true, 0, 3, knob (Param::RvcFileProtect, "Protect Consonants"));
    put (true, 0, 4, knob (Param::RvcFileSpeaker, "Speaker ID"));
    put (true, 1, 0, list (Param::RvcFileEar, "Pitch Algorithm"));
    put (true, 1, 1, list (Param::RvcFileEmbedder, "Embedder"));
    put (true, 1, 2, latch (Param::RvcFileAutotune, "AUTOTUNE"));
    put (true, 1, 3, knob (Param::RvcFileAutotuneAmount, "Autotune Strength"));
    put (true, 2, 0, latch (Param::RvcFileProposed, "PROPOSED PITCH"));
    put (true, 2, 1, knob (Param::RvcFileProposedHz, "Proposed Threshold"));
    put (true, 2, 2, latch (Param::RvcFileFormant, "FORMANTS"));
    put (true, 2, 3, knob (Param::RvcFileQuefrency, "Formant Quefrency"));
    put (true, 2, 4, knob (Param::RvcFileTimbre, "Formant Timbre"));
    put (true, 3, 0, list (Param::RvcFileCleanup, "Audio Cleanup"));
    put (true, 3, 1, knob (Param::RvcFileCleanupDb, "Reduction Limit"));
    put (true, 3, 2, list (Param::RvcFileHigh, "High Notes (RMVPE)"));
    put (true, 3, 3, knob (Param::RvcFileCeiling, "High Notes Ceiling"));

    live.setToggleState (true, juce::dontSendNotification);
    showSettings (false);
    listVoices();
    listNetworks();
    store.addChangeListener (this);
    refresh();
}

RvcView::~RvcView() { store.removeChangeListener (this); }

void RvcView::showSettings (bool f)
{
    showsFiles = f;
    (f ? files : live).setToggleState (true, juce::dontSendNotification);
    for (auto& c : cells)
        c.control->setVisible (c.forFiles == f);
    refresh();
    repaint();
}

void RvcView::setAll (bool f, bool)
{
    auto& history = processor.getEditHistory();
    history.beginAction();
    const auto section = f ? Section::RvcFile : Section::Rvc;
    for (int i = 0; i < voice::kNumParams; ++i)
        if (const auto& info = voice::paramInfo ((Param) i); info.section == section)
            if (auto* r = processor.getValueTreeState().getParameter (info.id))
                r->setValueNotifyingHost (r->getDefaultValue());
    history.endAction();
}

void RvcView::add (const juce::File& f)
{
    mayUse = false;
    message.clear();
    wrong = false;
    if (juce::File::createLegalFileName (f.getFileNameWithoutExtension()) == processor.getRvcVoiceId() && processor.wantsRvc()) // the same once more: the live engine lets go of its files first
    {
        processor.chooseRvcVoice ({});
        juce::Timer::callAfterDelay (700, [safe = juce::Component::SafePointer<RvcView> (this), f] { if (safe != nullptr) safe->add (f); });
        return;
    }
    if (! store.addVoice (f))
    {
        wrong = true;
        message = "Something else is being loaded at the moment. Try again when it is finished.";
    }
}

bool RvcView::isInterestedInFileDrag (const juce::StringArray& f) { return f.size() == 1 && juce::File (f[0]).hasFileExtension ("pth;index"); }

void RvcView::filesDropped (const juce::StringArray& f, int, int)
{
    const juce::File file (f[0]);
    if (file.hasFileExtension ("index"))
    {
        const auto r = store.addIndex (processor.getRvcVoiceId(), file);
        wrong = r.failed();
        message = r.getErrorMessage();
    }
    else
    {
        waiting = file;
        mayUse = true;
    }
    refresh();
    repaint();
}

void RvcView::changeListenerCallback (juce::ChangeBroadcaster*)
{
    // A voice that has just been added is the chosen one.
    if (! store.addingVoice() && store.voiceProblem().isEmpty() && (processor.getRvcVoiceId().isEmpty() || (int) store.voices().size() != voice.getNumItems()))
        if (const auto last = store.lastVoice(); last.isNotEmpty() && last != processor.getRvcVoiceId() && (processor.getRvcVoiceId().isEmpty() || (int) store.voices().size() > voice.getNumItems()))
            processor.chooseRvcVoice (last);
    listVoices();
    listNetworks();
    refresh();
    repaint();
}

void RvcView::listVoices()
{
    voice.clear (juce::dontSendNotification);
    const auto all = store.voices();
    for (int i = 0; i < (int) all.size(); ++i)
    {
        const auto& v = all[(std::size_t) i];
        voice.addItem (v.name, i + 1);
        if (v.id == processor.getRvcVoiceId())
            voice.setSelectedId (i + 1, juce::dontSendNotification);
    }
}

void RvcView::listNetworks()
{
    const int before = network.getSelectedId();
    network.clear (juce::dontSendNotification);
    for (int i = 0; i < (int) store.items().size(); ++i)
        if (const auto& item = store.items()[(std::size_t) i]; item.role[(std::size_t) Store::Rvc] > 0)
            network.addItem (item.title + (item.installed ? juce::String ("   installed") : "   " + megabytes ((double) item.recipe.bytes)), i + 2);
    network.addItem (juce::String ("Custom embedder") + (store.hasCustomEmbedder() ? "   installed" : ""), 1);
    network.setSelectedId (before > 0 ? before : network.getItemId (0), juce::dontSendNotification);
}

/** What the voice needs with the settings of both pages. */
std::vector<int> RvcView::lacking() const
{
    const auto s = processor.readSettings();
    const auto v = processor.getRvcVoice();
    auto all = store.lacking (v, s.choice (Param::RvcEmbedder), (large::PitchEar) s.choice (Param::RvcEar), false);
    for (const int i : store.lacking (v, s.choice (Param::RvcFileEmbedder), (large::PitchEar) s.choice (Param::RvcFileEar), s.choice (Param::RvcFileCleanup) == (int) large::Cleanup::Speech))
        if (std::find (all.begin(), all.end(), i) == all.end())
            all.push_back (i);
    return all;
}

juce::String RvcView::describe (int i) const
{
    const auto& r = store.items()[(std::size_t) i].recipe;
    const juce::URL u { juce::String (r.page) };
    return juce::String (r.file) + ", " + megabytes ((double) r.bytes) + ", licence " + juce::String (r.licence) + ", from " + u.getDomain() + "/" + u.getSubPath (false).replace ("%2F", "/").trimCharactersAtStart ("/");
}

void RvcView::refresh()
{
    const auto s = processor.readSettings();
    const auto v = processor.getRvcVoice();
    const bool busy = store.working() >= 0;
    addVoice.setButtonText (store.addingVoice() ? "STOP" : mayUse ? "YES, I MAY..." : "ADD VOICE...");
    addVoice.setEnabled (! busy || store.addingVoice());
    addIndex.setButtonText (v && v->index().existsAsFile() ? "DROP INDEX" : "INDEX...");
    addIndex.setEnabled (! busy && v && ! v->old);
    dropVoice.setEnabled (! busy && v);
    const bool at = s.choice (Param::Quality) == (int) voice::Quality::Rvc;
    useLive.setToggleState (at, juce::dontSendNotification);
    useLive.setButtonText (at ? "LIVE: ON" : "USE LIVE");
    useLive.setEnabled (at || (v && ! v->old));
    useFiles.setEnabled (v && ! v->old);

    const auto need = lacking();
    double bytes = 0.0;
    for (const int i : need)
        if (i >= 0)
            bytes += (double) store.items()[(std::size_t) i].recipe.bytes;
    loadNeeded.setVisible (bytes > 0.0 && ! busy);
    loadNeeded.setButtonText (asking == kNeeded ? "YES, LOAD " + megabytes (bytes) : "LOAD WHAT IS NEEDED, " + megabytes (bytes) + "...");
    const int i = network.getSelectedId() - 2;
    const bool custom = i < 0, installed = custom ? store.hasCustomEmbedder() : store.items()[(std::size_t) i].installed;
    load.setButtonText (busy ? "STOP" : custom ? "CHOOSE..." : installed ? "REMOVE" : asking == i ? "YES, LOAD" : "LOAD...");
    page.setEnabled (! custom);
    own.setEnabled (! custom && ! installed && ! busy);
    if (busy)
        repaint();

    // Knobs that do nothing at the moment are faint.
    const auto alpha = [this] (int row, int column, bool forFiles, bool on) {
        for (auto& c : cells)
            if (c.forFiles == forFiles && c.row == row && c.column == column)
                if (const float a = on ? 1.0f : 0.4f; std::abs (c.control->getAlpha() - a) > 0.01f)
                    c.control->setAlpha (a);
    };
    const bool index = v && v->index().existsAsFile(), many = v && v->kind.speakers > 1, sings = ! v || v->kind.pitch();
    alpha (0, 1, false, index);
    alpha (0, 1, true, index);
    alpha (0, 4, false, many);
    alpha (0, 4, true, many);
    for (const bool f : { false, true })
        for (const auto& [row, column] : { std::pair { 0, 0 }, std::pair { 1, 0 }, std::pair { 1, 2 }, std::pair { 2, 0 } })
            alpha (row, column, f, sings);
    alpha (1, 3, false, sings && s.on (Param::RvcAutotune));
    alpha (1, 3, true, sings && s.on (Param::RvcFileAutotune));
    alpha (2, 1, false, sings && s.on (Param::RvcProposed));
    alpha (2, 1, true, sings && s.on (Param::RvcFileProposed));
    for (const int column : { 3, 4 })
    {
        alpha (2, column, false, s.on (Param::RvcFormant));
        alpha (2, column, true, s.on (Param::RvcFileFormant));
    }
    alpha (3, 1, true, s.choice (Param::RvcFileCleanup) > 0);
    alpha (3, 2, true, s.choice (Param::RvcFileEar) == 0);
    alpha (3, 3, true, s.choice (Param::RvcFileEar) == 0 && s.choice (Param::RvcFileHigh) == 1);

    juce::String t;
    if (showsFiles)
        t = "What counts for whole recordings (page FILE).";
    else if (processor.wantsRvc())
    {
        const auto n = processor.getNaturalState();
        using Live = voices::LiveNatural::State;
        if (n.what == Live::Working)
        {
            t << "Now: ";
            if (n.chunk > 0)
                t << n.chunk * 10 << " ms at a time, ";
            t << juce::roundToInt (1000.0 * processor.getLatencySamples() / juce::jmax (1.0, processor.getSampleRate())) << " ms late, busy " << juce::roundToInt (100.0 * n.load) << " % of the time.";
        }
        else
            t = n.what == Live::Failed ? n.problem : juce::String ("The voice is being opened, " + juce::String (juce::roundToInt (100.0 * n.progress)) + " %.");
    }
    else
        t = "Chunk Size at Auto takes the shortest that this computer holds.";
    if (t != statusText)
    {
        statusText = t;
        repaint (status);
    }
}

void RvcView::resized()
{
    auto r = getLocalBounds().reduced (12, 10);
    auto left = r.removeFromLeft (juce::jlimit (330, 420, r.getWidth() * 36 / 100));
    r.removeFromLeft (10);
    settingsPanel = r;
    voicePanel = left.removeFromTop (left.getHeight() * 50 / 100);
    left.removeFromTop (8);
    networkPanel = left;

    auto v = voicePanel.reduced (12, 10);
    v.removeFromTop (20);
    voice.setBounds (v.removeFromTop (26));
    v.removeFromTop (6);
    auto b = v.removeFromTop (26);
    const int third = (b.getWidth() - 12) / 3;
    addVoice.setBounds (b.removeFromLeft (third + 10));
    b.removeFromLeft (6);
    addIndex.setBounds (b.removeFromLeft (third - 4));
    b.removeFromLeft (6);
    dropVoice.setBounds (b);
    auto use = v.removeFromBottom (30);
    useLive.setBounds (use.removeFromLeft (use.getWidth() / 2 - 3));
    use.removeFromLeft (6);
    useFiles.setBounds (use);
    voiceText = v.withTrimmedTop (6).withTrimmedBottom (4);

    auto n = networkPanel.reduced (12, 10);
    auto head = n.removeFromTop (22);
    loadNeeded.setBounds (head.removeFromRight (juce::jmin (230, head.getWidth() - 90)));
    n.removeFromTop (4);
    network.setBounds (n.removeFromTop (26));
    n.removeFromTop (6);
    b = n.removeFromTop (26);
    load.setBounds (b.removeFromLeft (104));
    b.removeFromLeft (6);
    page.setBounds (b.removeFromLeft (64));
    b.removeFromLeft (6);
    own.setBounds (b.removeFromLeft (juce::jmin (110, b.getWidth())));
    networkText = n.withTrimmedTop (6);

    auto g = settingsPanel.reduced (12, 10);
    head = g.removeFromTop (26);
    live.setBounds (head.removeFromLeft (76));
    head.removeFromLeft (4);
    files.setBounds (head.removeFromLeft (76));
    defaults.setBounds (head.removeFromRight (150));
    status = head.reduced (12, 0);
    g.removeFromTop (8);
    const float w = (float) g.getWidth() / 5.0f, h = (float) g.getHeight() / 4.0f;
    for (auto& c : cells)
        c.control->setBounds (juce::Rectangle<float> ((float) g.getX() + w * (float) c.column, (float) g.getY() + h * (float) c.row, w, h).reduced (3.0f, 3.0f).toNearestInt());
}

void RvcView::paint (juce::Graphics& g)
{
    const auto panel = [&g] (juce::Rectangle<int> a) {
        g.setColour (colours::background.withAlpha (0.5f));
        g.fillRoundedRectangle (a.toFloat(), 6.0f);
        g.setColour (colours::panelEdge);
        g.drawRoundedRectangle (a.toFloat().reduced (0.5f), 6.0f, 1.0f);
    };
    panel (voicePanel);
    panel (networkPanel);
    panel (settingsPanel);
    g.setColour (colourOf (Section::Rvc));
    g.setFont (font (12.5f, true));
    g.drawText ("VOICE OF RVC OR APPLIO", voicePanel.reduced (12, 10).removeFromTop (16), juce::Justification::centredLeft, true);
    const auto need = lacking();
    g.setColour (need.empty() ? colourOf (Section::Rvc) : colours::warning);
    g.drawText (need.empty() ? "NETWORKS: ALL HERE" : "NETWORKS", networkPanel.reduced (12, 10).removeFromTop (22).withTrimmedRight (loadNeeded.isVisible() ? loadNeeded.getWidth() + 6 : 0), juce::Justification::centredLeft, true);

    g.setFont (font (12.5f));
    const auto v = processor.getRvcVoice();
    juce::String t;
    auto colour = colours::textSecondary;
    if (store.addingVoice())
        t = store.activity();
    else if (mayUse)
    {
        t = "May you use this voice? It is yours, or its person has agreed. Then " + (waiting != juce::File() ? "press YES for " + waiting.getFileName() + "." : juce::String ("press YES and choose the file."));
        colour = colours::textPrimary;
    }
    else if (message.isNotEmpty() || store.voiceProblem().isNotEmpty())
    {
        t = message.isNotEmpty() ? message : store.voiceProblem();
        colour = wrong || message.isEmpty() ? colours::warning : colours::good;
    }
    else if (v)
    {
        t = v->about() + ". " + (v->old ? juce::String() : v->index().existsAsFile() ? "With its index." : "Without an index: Search Feature Ratio has nothing to go by.");
        colour = v->old ? colours::warning : colour;
    }
    else if (processor.getRvcVoiceId().isNotEmpty())
    {
        t = "This session uses the voice " + (processor.getRvcVoiceName().isNotEmpty() ? processor.getRvcVoiceName() : processor.getRvcVoiceId()) + ", which is not on this computer. Add its .pth.";
        colour = colours::warning;
    }
    else
        t = "Add the small .pth that a training with RVC or Applio leaves behind (55 MB or so), or drop it here. Versions 1 and 2, 24 to 48 kHz, HiFi-GAN, MRF HiFi-GAN and RefineGAN. An index beside it comes along.";
    g.setColour (colour);
    g.drawFittedText (t, voiceText, juce::Justification::topLeft, juce::jmax (2, voiceText.getHeight() / 16), 0.9f);

    const int i = network.getSelectedId() - 2;
    colour = colours::textSecondary;
    if (store.working() >= 0 && ! store.addingVoice())
        t = (store.settingEmbedder() ? juce::String ("Your embedder") : store.items()[(std::size_t) store.working()].title) + ": " + store.activity();
    else if (asking == kNeeded)
    {
        t.clear();
        for (const int k : need)
            if (k >= 0)
                t << (t.isEmpty() ? "" : "\n") << describe (k) << ".";
        t << "\nTheir fingerprints are checked before anything is used.";
        colour = colours::textPrimary;
    }
    else if (std::find (need.begin(), need.end(), -1) != need.end())
    {
        t = "The embedder is set to Custom, and there is none yet: choose Custom embedder above, then your pytorch_model.bin.";
        colour = colours::warning;
    }
    else if (i < 0)
        t = "A HuBERT of the usual size that you have trained yourself (pytorch_model.bin). Its voices must have been trained with it too.";
    else
    {
        const auto& item = store.items()[(std::size_t) i];
        t = item.problem.isNotEmpty() ? item.problem : asking == i ? describe (i) + ". Its fingerprint is checked before anything is used." : item.purpose + " Licence " + juce::String (item.recipe.licence) + ".";
        colour = item.problem.isNotEmpty() ? colours::warning : asking == i ? colours::textPrimary : colour;
    }
    g.setColour (colour);
    g.setFont (font (12.0f));
    g.drawFittedText (t, networkText, juce::Justification::topLeft, juce::jmax (2, networkText.getHeight() / 15), 0.85f);

    g.setColour (colours::textSecondary);
    g.setFont (font (12.0f));
    g.drawFittedText (statusText, status, juce::Justification::centredLeft, 2, 0.85f);
}
} // namespace zygote::ui
