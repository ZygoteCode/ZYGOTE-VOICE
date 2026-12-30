#include "PluginEditor/PluginEditor.h"

#include "PluginProcessor/PluginProcessor.h"

namespace zygote
{
using voice::Param;
using voice::Section;
using Slot = voice::VoiceEngine::Slot;
namespace c = ui::colours;

ZygoteVoiceEditor::ZygoteVoiceEditor (ZygoteVoiceProcessor& p)
    : AudioProcessorEditor (p),
      processor (p),
      presetBar (p.getPresetManager(), p.getValueTreeState(),
                 [this] {
                     for (auto* prm : processor.getParameters())
                         if (auto* r = dynamic_cast<juce::RangedAudioParameter*> (prm))
                             if (! params::isExcludedFromPresets (r->getParameterID()))
                                 r->setValueNotifyingHost (r->getDefaultValue());
                 }),
      quality (p.getValueTreeState(), Param::Quality, "Quality"),
      material (p.getValueTreeState(), Param::Material, "Material"),
      monitor (p.getValueTreeState(), Param::Monitor, "Monitor"),
      match (p.getValueTreeState(), Param::GainMatch, "MATCH"),
      bypass (p.getValueTreeState(), Param::Bypass, "BYPASS"),
      input (p.getValueTreeState(), Param::InputGain, c::metalLight, "Input"),
      output (p.getValueTreeState(), Param::OutputGain, c::metalLight, "Output"),
      mix (p.getValueTreeState(), Param::Mix, c::accent, "Mix"),
      browser (p),
      restore (p, feed),
      chain (p, feed),
      file (p),
      rvc (p),
      networks (p)
{
    auto& s = p.getValueTreeState();
    presetBar.onEditBegin = [this] { processor.getEditHistory().beginAction(); };
    presetBar.onEditEnd = [this] { processor.getEditHistory().endAction(); };
    undoButton.setTooltip ("Undo (Ctrl+Z). A preset or an A/B switch is one step.");
    redoButton.setTooltip ("Redo (Ctrl+Shift+Z or Ctrl+Y).");
    undoButton.onClick = [this] { processor.getEditHistory().undo(); refreshHistoryButtons(); };
    redoButton.onClick = [this] { processor.getEditHistory().redo(); refreshHistoryButtons(); };
    for (auto* b : { &slotA, &slotB })
    {
        b->setTooltip ("Two complete settings to compare. Both are saved with the session.");
        b->setColour (juce::TextButton::buttonOnColourId, c::accent.withAlpha (0.55f));
    }
    copySlot.setTooltip ("Copy the settings you hear to the other slot.");
    slotA.onClick = [this] { processor.getEditHistory().selectSlot (0); refreshHistoryButtons(); };
    slotB.onClick = [this] { processor.getEditHistory().selectSlot (1); refreshHistoryButtons(); };
    copySlot.onClick = [this] { processor.getEditHistory().copyToOtherSlot(); refreshHistoryButtons(); };
    quality.sideBySide = material.sideBySide = monitor.sideBySide = true;
    targetButton.setTooltip ("The voice to convert to. Click to open the library.");
    targetButton.setColour (juce::TextButton::buttonColourId, ui::colourOf (Section::Identity).withAlpha (0.35f));
    targetButton.onClick = [this] { showView (theirs ? View::Rvc : View::Voices); };
    rvc.onFiles = [this] { file.followEngine(); showView (View::File); };
    file.onRvc = [this] { showView (View::Rvc); };
    profileButton.setTooltip ("What is normal for your voice (pitch, loudness, effort) is learnt from the first eight seconds and saved with the session. Learn it again for another singer or microphone.");
    profileButton.onClick = [this] { processor.learnProfileAgain(); };

    const char* names[] = { "VOICES", "RESTORE", "PERFORMANCE", "SPECTRUM", "CHAIN", "FILE", "RVC", "NETWORKS" };
    const char* tips[] = { "The library: make, choose, compare and delete voices.", "Repair a damaged recording, before the voice change or without one.", "Waveform, pitch and spectrum of source and result.", "Source, result and change over time and frequency.",
                           "The stages of the conversion and what they do now.", "Convert or restore whole files, and load the networks.", "Voices that were trained with RVC or Applio: choose them, and set them live and for files.", "The networks of this build." };
    for (int i = 0; i < (int) View::Count; ++i)
    {
        auto& t = tabs[(std::size_t) i];
        t.setButtonText (names[i]);
        t.setTooltip (tips[i]);
        t.setClickingTogglesState (true);
        t.setRadioGroupId (0x7ab5);
        t.setColour (juce::TextButton::buttonOnColourId, c::panelRaised.brighter (0.28f));
        t.setColour (juce::TextButton::textColourOnId, c::textPrimary);
        t.onClick = [this, i] { if (tabs[(std::size_t) i].getToggleState()) showView ((View) i); };
        addAndMakeVisible (t);
    }
    for (juce::Component* comp : std::initializer_list<juce::Component*> { &presetBar, &undoButton, &redoButton, &slotA, &slotB, &copySlot, &quality, &material, &monitor, &match, &bypass, &input, &output, &mix, &inMeter,
                                                                          &outMeter, &targetButton, &profileButton })
        addAndMakeVisible (comp);
    for (juce::Component* comp : std::initializer_list<juce::Component*> { &browser, &restore, &performance, &spectrogram, &chain, &file, &rvc, &networks })
        addChildComponent (comp);

    const auto group = [&] (Section section, const juce::String& title) {
        Group x { section, title, {}, {}, {} };
        for (int i = 0; i < voice::kNumParams; ++i)
            if (voice::paramInfo ((Param) i).section == section)
            {
                x.controls.push_back (ui::makeControl (s, (Param) i, ui::colourOf (section)));
                addAndMakeVisible (*x.controls.back());
                x.parameters.push_back ((Param) i);
            }
        groups.push_back (std::move (x));
    };
    if (p.getNetworks().ready())
    {
        group (Section::Identity, "IDENTITY");
        group (Section::Pitch, "PITCH");
        group (Section::Performance, "PERFORMANCE");
        group (Section::Lane, "SECOND LANE");
    }
    else // a build without networks for the light engine: only what the natural one follows
    {
        const auto some = [&] (Section colour, const juce::String& title, std::initializer_list<Param> which) {
            Group x { colour, title, {}, {}, {} };
            for (const auto q : which)
            {
                x.controls.push_back (ui::makeControl (s, q, ui::colourOf (colour)));
                x.parameters.push_back (q);
                addAndMakeVisible (*x.controls.back());
            }
            groups.push_back (std::move (x));
        };
        some (Section::Identity, "LIVE AND FILES", { Param::ConvertOn, Param::PitchMode, Param::Transpose, Param::Expression, Param::Envelope });
        some (Section::Performance, "FILES", { Param::Similarity, Param::Emotion, Param::Breath });
        for (int i = 0; i < voice::kNumQualities; ++i)
            quality.box.setItemEnabled (i + 1, false);
    }

    setLookAndFeel (&lookAndFeel); // after the children exist: they rebuild their value boxes with it
    setWantsKeyboardFocus (true);
    setResizable (true, true);
    setResizeLimits (1100, 720, 2200, 1440);
    setSize (1300, 840);
    tabs[0].setToggleState (true, juce::dontSendNotification);
    showView (View::Voices);
    refreshHistoryButtons();
    refreshVoices();
    processor.setDisplayWanted (true);
    startTimerHz (30);
}

ZygoteVoiceEditor::~ZygoteVoiceEditor()
{
    stopTimer();
    processor.setDisplayWanted (false);
    processor.getRenderer().onFinished = nullptr;
    processor.getEditHistory().commitOpenActions();
    setLookAndFeel (nullptr);
}

void ZygoteVoiceEditor::showView (View v)
{
    view = v;
    tabs[(std::size_t) v].setToggleState (true, juce::dontSendNotification);
    juce::Component* all[] { &browser, &restore, &performance, &spectrogram, &chain, &file, &rvc, &networks };
    for (int i = 0; i < (int) View::Count; ++i)
        all[i]->setVisible (i == (int) v);
}

void ZygoteVoiceEditor::refreshHistoryButtons()
{
    const auto& h = processor.getEditHistory();
    undoButton.setEnabled (h.canUndo());
    redoButton.setEnabled (h.canRedo());
    slotA.setToggleState (h.getActiveSlot() == 0, juce::dontSendNotification);
    slotB.setToggleState (h.getActiveSlot() == 1, juce::dontSendNotification);
    copySlot.setButtonText (h.getActiveSlot() == 0 ? "A>B" : "B>A");
    historyCount = h.getChangeCount();
}

void ZygoteVoiceEditor::refreshVoices()
{
    const auto& a = processor.getVoice (Slot::TargetA);
    juce::String t = a.id.isEmpty() ? juce::String ("CHOOSE A TARGET VOICE") : a.name;
    if (a.problem.isNotEmpty() && ! natural) // what the light engine lacks
        t << "  (" << a.problem << ")";
    if (theirs)
    {
        const auto v = processor.getRvcVoice();
        t = v ? v->name + "   (RVC)" : juce::String ("CHOOSE A VOICE OF RVC");
    }
    targetButton.setButtonText (t);
    voiceGeneration = processor.getVoiceGeneration();
}

bool ZygoteVoiceEditor::keyPressed (const juce::KeyPress& k)
{
    const auto mods = k.getModifiers();
    if (! mods.isCommandDown())
        return false;
    const auto code = juce::CharacterFunctions::toLowerCase ((juce::juce_wchar) k.getKeyCode());
    if (code == 'z' || code == 'y')
    {
        if (code == 'y' || mods.isShiftDown())
            processor.getEditHistory().redo();
        else
            processor.getEditHistory().undo();
        refreshHistoryButtons();
        return true;
    }
    return false;
}

void ZygoteVoiceEditor::refreshFromProcessor()
{
    const bool added = feed.pull (processor);
    const auto& t = feed.telemetry();
    inMeter.push (t.inputDb, t.inputPeak);
    outMeter.push (t.outputDb, t.outputPeak);
    if (view == View::Performance)
    {
        performance.setNatural (! processor.getNetworks().ready() || (processor.wantsNatural() && processor.getNaturalState().what != voices::LiveNatural::State::Failed));
        performance.repaint();
    }
    else if (view == View::Restore)
        restore.repaint();
    else if (view == View::Spectrogram && added)
        spectrogram.refresh();
    if (++slowTick % 6 != 0)
        return;
    if (view == View::Voices)
        browser.refresh();
    else if (view == View::Chain)
        chain.repaint();
    else if (view == View::File)
        file.refresh();
    else if (view == View::Rvc)
        rvc.refresh();
    presetBar.update();
    if (processor.getEditHistory().getChangeCount() != historyCount)
        refreshHistoryButtons();
    if (processor.getVoiceGeneration() != voiceGeneration)
        refreshVoices();
    const bool now_ = processor.wantsNatural() && processor.getNaturalState().what != voices::LiveNatural::State::Failed, asRvc = processor.readSettings().choice (Param::Quality) == (int) voice::Quality::Rvc;
    if (now_ != natural || asRvc != theirs || (asRvc && rvcShown != processor.getRvcVoiceId()))
    {
        natural = now_;
        theirs = asRvc;
        rvcShown = processor.getRvcVoiceId();
        refreshVoices();
        for (auto& g : groups)
            for (std::size_t k = 0; k < g.controls.size(); ++k)
            {
                const auto q = g.parameters[k];
                g.controls[k]->setAlpha ((theirs && q != Param::ConvertOn) || (natural && groups.size() > 2 && ! voices::LiveNatural::uses (q)) ? 0.35f : 1.0f);
            }
    }

    const auto db = [] (float v) { return v > -100.0f ? juce::String (v, 1) + " dB" : juce::String ("-"); };
    const auto& f = t.frame;
    const auto s = processor.readSettings();
    const juce::String left = "SOURCE " + ui::hertz (f.sourceF0) + "     RESULT " + ui::hertz (f.targetF0) + "     LEVEL " + db (t.inputDb) + "     " + (f.singing ? "SINGING" : "SPEECH");
    const auto ms = "     LATENCY " + juce::String (juce::roundToInt (1000.0 * t.latency / juce::jmax (1.0, feed.sampleRate()))) + " ms";
    juce::String now;
    if (processor.wantsNatural())
    {
        using Natural = voices::LiveNatural::State;
        const auto n = processor.getNaturalState();
        const auto percent = juce::String (juce::roundToInt (100.0 * n.progress)) + " %";
        const juce::String engine = processor.wantsRvc() ? "RVC: " : "NATURAL: ";
        const juce::String doing = processor.wantsRvc() ? juce::String (s.on (Param::RestoreOn) ? "RVC: CONVERTING (NO RESTORATION WITH RVC VOICES LIVE)" : "RVC: CONVERTING") : s.on (Param::ConvertOn) && processor.getVoice (Slot::TargetA).id.isNotEmpty() ? (s.on (Param::RestoreOn) ? "NATURAL: RESTORING, CONVERTING" : "NATURAL: CONVERTING") : "NATURAL: RESTORING";
        if (n.what == Natural::Listening)
            now = "NATURAL: GETTING TO KNOW YOUR VOICE, " + percent;
        else if (n.what == Natural::Opening)
            now = engine + "OPENING THE NETWORKS, " + percent;
        else if (n.what == Natural::Failed)
            now = (processor.getNetworks().ready() ? "LIGHT ENGINE. " : "ORIGINAL PASSES. ") + n.problem;
        else if (n.tooSlow())
            now = "TOO SLOW: THIS COMPUTER NEEDS " + juce::String (n.load, 1) + " s FOR 1 s OF SOUND";
        else
            now = doing + ", " + juce::String (juce::roundToInt (100.0 * n.load)) + " % OF THE TIME";
    }
    const juce::String right = now.isNotEmpty() ? now + ms : juce::String (t.voice ? (t.restoring ? "RESTORING, CONVERTING" : "CONVERTING") : t.restoring ? "RESTORING" : (processor.getNetworks().ready() ? "NO VOICE: ORIGINAL PASSES" : "NO VOICE, NO RESTORATION: ORIGINAL PASSES")) + "     LATENCY "
                               + juce::String (1000.0 * t.latency / juce::jmax (1.0, feed.sampleRate()), 1) + " ms";
    juce::String source;
    if (theirs)
    {
        const auto v = processor.getRvcVoice();
        source = v ? v->about() : processor.getRvcVoiceId().isNotEmpty() ? processor.getRvcVoiceName() + " is not on this computer" : juce::String ("No voice of RVC is chosen: page RVC");
    }
    else if (const double usual = processor.usualPitch(); processor.wantsNatural() && processor.getNaturalState().what == voices::LiveNatural::State::Working)
        source = usual > 0.0 ? "Your voice: usually " + ui::hertz (usual) + " (" + ui::noteName (usual) + ")" : juce::String ("Learning your voice: eight seconds of it are enough");
    else if (processor.hasProfile())
        source = "Your voice: usually " + ui::hertz (std::exp2 (processor.getProfile().normal.mu)) + " (" + ui::noteName (std::exp2 (processor.getProfile().normal.mu)) + ")" + (processor.getProfile().singing ? ", singing" : ", speech");
    else
        source = "Learning your voice: " + juce::String (juce::jlimit (0.0, 8.0, f.learnt), 1) + " of 8 s";
    if (left != stripLeft || right != stripRight || source != sourceText)
    {
        stripLeft = left;
        stripRight = right;
        sourceText = source;
        repaint (stripArea);
        repaint (voiceArea);
    }
}

void ZygoteVoiceEditor::paint (juce::Graphics& g)
{
    g.fillAll (c::background);
    juce::ColourGradient light (juce::Colours::white.withAlpha (0.03f), 0.0f, 0.0f, juce::Colours::transparentWhite, 0.0f, 90.0f, false);
    g.setGradientFill (light);
    g.fillRect (getLocalBounds().removeFromTop (90));
    g.setColour (c::panelEdge);
    g.drawHorizontalLine (55, 0.0f, (float) getWidth());
    g.setColour (c::textPrimary);
    g.setFont (ui::displayFont (20.0f));
    g.drawText ("ZYGOTE VOICE", 18, 0, 190, 56, juce::Justification::centredLeft);
    ui::drawPanel (g, displayArea.toFloat());
    ui::drawPanel (g, stripArea.toFloat(), 6.0f);
    g.setFont (ui::font (11.5f, true));
    g.setColour (c::textSecondary);
    g.drawText (stripLeft, stripArea.reduced (12, 0), juce::Justification::centredLeft);
    g.drawText (stripRight, stripArea.reduced (12, 0), juce::Justification::centredRight);
    g.setFont (ui::font (13.0f));
    g.drawText (sourceText, voiceArea.withTrimmedRight (voiceArea.getWidth() / 2 + 130), juce::Justification::centredLeft, true);
    g.setColour (c::metalDark);
    const float y = (float) voiceArea.getCentreY(), x = (float) voiceArea.getCentreX() - 10.0f;
    g.drawArrow ({ x, y, x + 22.0f, y }, 2.0f, 8.0f, 8.0f);
    for (const auto& x2 : groups)
    {
        ui::drawPanel (g, x2.area.toFloat(), 6.0f);
        g.setColour (ui::colourOf (x2.section));
        g.setFont (ui::font (11.5f, true));
        g.drawText (x2.title, x2.area.reduced (10, 5).removeFromTop (14), juce::Justification::centredLeft);
    }
}

void ZygoteVoiceEditor::resized()
{
    auto r = getLocalBounds();
    auto header = r.removeFromTop (56).reduced (10, 12);
    header.removeFromLeft (190);
    bypass.setBounds (header.removeFromRight (84));
    match.setBounds (header.removeFromRight (78));
    header.removeFromRight (6);
    quality.setBounds (header.removeFromRight (176).expanded (0, 2));
    header.removeFromRight (8);
    copySlot.setBounds (header.removeFromRight (44).reduced (2, 0));
    slotB.setBounds (header.removeFromRight (30).reduced (2, 0));
    slotA.setBounds (header.removeFromRight (30).reduced (2, 0));
    header.removeFromRight (6);
    redoButton.setBounds (header.removeFromRight (54).reduced (2, 0));
    undoButton.setBounds (header.removeFromRight (54).reduced (2, 0));
    header.removeFromRight (8);
    presetBar.setBounds (header);

    r.reduce (10, 6);
    auto left = r.removeFromLeft (76), right = r.removeFromRight (76);
    r.reduce (8, 0);
    const int knob = juce::jlimit (84, 110, getHeight() / 8);
    mix.setBounds (left.removeFromBottom (knob));
    input.setBounds (left.removeFromBottom (knob));
    inMeter.setBounds (left.withTrimmedBottom (6).reduced (4, 0));
    output.setBounds (right.removeFromBottom (knob));
    outMeter.setBounds (right.withTrimmedBottom (6).reduced (4, 0));

    voiceArea = r.removeFromTop (32);
    {
        auto v = voiceArea;
        auto target = v.removeFromRight (v.getWidth() / 2 - 24);
        targetButton.setBounds (target.reduced (0, 2));
        profileButton.setBounds (v.removeFromRight (150).withTrimmedRight (40).reduced (0, 4));
    }
    r.removeFromTop (4);
    auto bar = r.removeFromTop (26);
    material.setBounds (bar.removeFromRight (180));
    monitor.setBounds (bar.removeFromRight (190));
    const int tab = juce::jmin (112, bar.getWidth() / (int) tabs.size());
    for (auto& t : tabs)
        t.setBounds (bar.removeFromLeft (tab).reduced (2, 0));
    r.removeFromTop (6);

    // Two rows of controls: identity and pitch above, performance and the second lane below.
    const int rowHeight = juce::jlimit (104, 150, juce::roundToInt ((float) getHeight() * 0.145f));
    auto lower = r.removeFromBottom (rowHeight);
    r.removeFromBottom (6);
    const auto upper = groups.size() > 2 ? r.removeFromBottom (rowHeight) : juce::Rectangle<int>();
    if (groups.size() > 2)
        r.removeFromBottom (6);
    const auto place = [this] (juce::Rectangle<int> row, int a, int b) {
        const int na = (int) groups[(std::size_t) a].controls.size(), nb = (int) groups[(std::size_t) b].controls.size();
        const int split = (row.getWidth() - 8) * na / (na + nb);
        groups[(std::size_t) a].area = row.removeFromLeft (split);
        row.removeFromLeft (8);
        groups[(std::size_t) b].area = row;
        for (const int i : { a, b })
        {
            auto& g = groups[(std::size_t) i];
            auto area = g.area.reduced (6, 4).withTrimmedTop (16);
            const float w = (float) area.getWidth() / (float) g.controls.size();
            for (std::size_t k = 0; k < g.controls.size(); ++k)
                g.controls[k]->setBounds (juce::Rectangle<float> ((float) area.getX() + w * (float) k, (float) area.getY(), w, (float) area.getHeight()).reduced (1.0f, 0.0f).toNearestInt());
        }
    };
    if (groups.size() > 2)
    {
        place (upper, 0, 1);
        place (lower, 2, 3);
    }
    else
        place (lower, 0, 1);
    stripArea = r.removeFromBottom (24);
    r.removeFromBottom (6);
    displayArea = r;
    for (juce::Component* comp : std::initializer_list<juce::Component*> { &browser, &restore, &performance, &spectrogram, &chain, &file, &rvc, &networks })
        comp->setBounds (displayArea);
}
} // namespace zygote
