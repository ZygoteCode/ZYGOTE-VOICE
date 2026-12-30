#include "UI/Pages.h"

#include "UI/Displays.h"
#include "Voices/SoundFile.h"

namespace zygote::ui
{
using voice::Param;
using voice::Section;
using Slot = voice::VoiceEngine::Slot;

// ---- chain ------------------------------------------------------------------------------------------------

ChainView::ChainView (ZygoteVoiceProcessor& p, const SignalFeed& f) : processor (p), feed (f)
{
    setTitle ("Chain");
    setTooltip ("What happens to your voice, stage by stage. Everything that is not exchanged goes straight from the source analysis to the synthesis.");
}

void ChainView::paint (juce::Graphics& g)
{
    const auto s = processor.readSettings();
    const auto& t = feed.telemetry();
    const bool nets = processor.getNetworks().ready(), working = t.voice, restore = s.on (Param::RestoreOn);
    const auto lane = [&] (Slot slot) { return processor.getVoice (slot).name.isNotEmpty() ? processor.getVoice (slot).name : juce::String ("no voice"); };
    const auto percent = [&s] (Param p) { return juce::String (juce::roundToInt (s[p])) + " %"; };
    struct Box
    {
        juce::String title, line1, line2;
        juce::Colour colour;
        bool active;
    };
    const juce::String blend = s[Param::Blend] > 0.5f && processor.getVoice (Slot::TargetB).name.isNotEmpty() ? " + " + percent (Param::Blend) + " " + lane (Slot::TargetB) : juce::String();
    using Natural = voices::LiveNatural::State;
    const auto state = processor.getNaturalState();
    const bool natural = ! nets || (processor.wantsNatural() && state.what != Natural::Failed), at = processor.wantsNatural() && state.what == Natural::Working, another = s.on (Param::ConvertOn) && processor.getVoice (Slot::TargetA).id.isNotEmpty();
    const auto size = large::NaturalMoments::kSizes[s.choice (Param::Quality) == (int) voice::Quality::NaturalFast ? 0 : 1];
    const auto rows = [] (int n) { return juce::String (juce::roundToInt (n * 512000.0 / 44100.0)) + " ms"; };
    const Box anew[] = {
        { "EAR", "what is said,", restore ? "heard through the damage" : "moment by moment", colours::accent, at },
        { "PITCH", t.frame.sourceF0 > 0.0 ? hertz (t.frame.sourceF0) : juce::String ("unvoiced"), another ? "moved by " + juce::String (processor.movedBy(), 1) + " semitones" : juce::String ("as it is"), colourOf (Section::Pitch), at },
        { "MOUTH", another ? "how you move it," : "the recording itself,", another ? "without your voice" : "as far as it can be heard", colourOf (Section::Performance), at },
        { "THE VOICE", another || s.on (Param::SamePerson) ? lane (Slot::TargetA) : juce::String ("your own"), "nine seconds of it", colourOf (Section::Identity), at },
        { "THE WALK", "from noise to a voice", "in four steps, " + rows (size.chunk) + " at a time", colourOf (Section::Identity), at },
        { "SOUND", "every sample is new", {}, colours::metalLight, at },
        { "LOUDNESS", "your accents " + percent (Param::Expression), "and your pauses", colourOf (Section::Performance), at },
    };
    const auto theirs = processor.wantsRvc() ? processor.getRvcVoice() : std::nullopt;
    const Box rvc[] = {
        { "EAR", "what is said:", theirs ? juce::String (networks::LargeStore::embedderOf (*theirs, s.choice (Param::RvcEmbedder)) == networks::LargeStore::ContentVec ? "ContentVec" : "the voice's own embedder") : juce::String(), colours::accent, at },
        { "PITCH", t.frame.sourceF0 > 0.0 ? hertz (t.frame.sourceF0) : juce::String ("unvoiced"), "by " + params::valueText (Param::RvcEar, s[Param::RvcEar]) + ", moved by " + juce::String (processor.movedBy(), 1) + " semitones", colourOf (Section::Pitch), at },
        { "INDEX", theirs && theirs->index().existsAsFile() ? percent (Param::RvcIndex) + " of the way" : juce::String ("none"), "to the sounds of the voice", colourOf (Section::Rvc), at && s[Param::RvcIndex] > 0.5f && theirs && theirs->index().existsAsFile() },
        { "WORDS", "of the voice,", "with its own accent", colourOf (Section::Rvc), at },
        { "THE VOICE", theirs ? theirs->name : juce::String(), theirs ? juce::String (theirs->kind.rate() / 1000) + " kHz, every sample is new" : juce::String(), colourOf (Section::Identity), at },
        { "LOUDNESS", s[Param::RvcEnvelope] > 99.5f ? juce::String ("of the voice") : juce::String (juce::roundToInt (100.0f - s[Param::RvcEnvelope])) + " % yours", {}, colourOf (Section::Performance), at },
    };
    const Box light[] = {
        { "SOURCE ANALYSIS", "pitch, harmonics, noise", t.frame.sourceF0 > 0.0 ? hertz (t.frame.sourceF0) : juce::String ("unvoiced"), colours::metalLight, true },
        { "RESTORATION", ! restore ? juce::String ("off") : processor.getNetworks().canMend() ? "clean " + percent (Param::Restore) + ", missing " + percent (Param::Lost) : juce::String ("no network: enhance only"), restore ? "enhance " + percent (Param::Enhance) : juce::String(), colourOf (Section::Restoration), restore },
        { "LISTENER", "what is said", nets ? "256 numbers per frame" : "no network", colours::accent, working },
        { "PERFORMANCE", "effort " + percent (Param::Emotion) + ", register " + percent (Param::Register), ! t.frame.singing ? "speech" : t.frame.heardSinging || s[Param::Material] > 1.5f ? "singing" : "in doubt, key kept", colourOf (Section::Performance), working },
        { "IDENTITY OPERATOR", lane (Slot::TargetA) + blend, "certainty " + juce::String (juce::roundToInt (100.0f * t.frame.confidence)) + " %", colourOf (Section::Identity), working },
        { "PERFORMANCE MAP", "similarity " + percent (Param::Similarity), "timbre " + percent (Param::Timbre) + ", consistency " + percent (Param::Stability), colourOf (Section::Identity), working },
        { "DIRECT SYNTHESIS", "your partials and breath,", "envelope and pitch of the target", colourOf (Section::Pitch), true },
    };
    auto r = getLocalBounds().toFloat().reduced (14.0f, 12.0f);
    const Box* const main = theirs ? rvc : natural ? anew : light;
    const bool two = ! natural && s.on (Param::LayerOn);
    auto top = r.removeFromTop (r.getHeight() * (two ? 0.5f : 0.62f));
    const int n = (int) (theirs ? std::size (rvc) : natural ? std::size (anew) : std::size (light));
    const float w = top.getWidth() / (float) n;
    const auto draw = [&g] (juce::Rectangle<float> b, const Box& x) {
        g.setColour (colours::panelRaised);
        g.fillRoundedRectangle (b, 6.0f);
        g.setColour (x.active ? x.colour : colours::panelEdge);
        g.drawRoundedRectangle (b.reduced (0.7f), 6.0f, 1.4f);
        auto i = b.reduced (8.0f, 8.0f);
        g.setFont (font (11.5f, true));
        g.setColour (x.active ? x.colour : colours::textMuted);
        g.drawFittedText (x.title, i.removeFromTop (18.0f).toNearestInt(), juce::Justification::centred, 1);
        g.setFont (font (11.0f));
        g.setColour (colours::textSecondary);
        g.drawFittedText (x.line1, i.removeFromTop (i.getHeight() * 0.5f).toNearestInt(), juce::Justification::centred, 2);
        g.drawFittedText (x.line2, i.toNearestInt(), juce::Justification::centred, 2);
    };
    for (int i = 0; i < n; ++i)
    {
        auto cell = top.withX (top.getX() + w * (float) i).withWidth (w);
        const auto b = cell.reduced (7.0f, 14.0f);
        if (i > 0)
        {
            g.setColour (colours::metalDark);
            g.drawArrow ({ cell.getX() - 7.0f, cell.getCentreY(), cell.getX() + 7.0f, cell.getCentreY() }, 1.6f, 7.0f, 6.0f);
        }
        draw (b, main[i]);
    }
    if (two)
    {
        auto second = r.removeFromTop (r.getHeight() * 0.62f);
        const auto voiceName = processor.getVoice (Slot::Second).name.isNotEmpty() ? lane (Slot::Second) : lane (Slot::TargetA);
        const Box lanes[] = { { "IDENTITY OPERATOR 2", voiceName, params::valueText (Param::LayerPitch, s[Param::LayerPitch]), colourOf (Section::Lane), working },
                              { "PERFORMANCE MAP 2", "own memory, same settings", {}, colourOf (Section::Lane), working },
                              { "DIRECT SYNTHESIS 2", params::valueText (Param::LayerLevel, s[Param::LayerLevel]) + ", " + params::valueText (Param::LayerPan, s[Param::LayerPan]), params::valueText (Param::LayerDelay, s[Param::LayerDelay]), colourOf (Section::Lane), true } };
        for (int i = 0; i < 3; ++i)
        {
            const auto cell = second.withX (top.getX() + w * (float) (i + n - 3)).withWidth (w);
            g.setColour (colours::metalDark);
            if (i == 0)
                g.drawArrow ({ cell.getX() - 7.0f, second.getY() - 8.0f, cell.getX() + 7.0f, cell.getCentreY() }, 1.6f, 7.0f, 6.0f);
            else
                g.drawArrow ({ cell.getX() - 7.0f, cell.getCentreY(), cell.getX() + 7.0f, cell.getCentreY() }, 1.6f, 7.0f, 6.0f);
            draw (cell.reduced (7.0f, 6.0f), lanes[i]);
        }
    }
    g.setFont (font (12.0f));
    g.setColour (colours::textSecondary);
    const double ms = 1000.0 * t.latency / juce::jmax (1.0, feed.sampleRate());
    juce::String text = "Latency " + juce::String (ms, 1) + " ms, reported to the host. Without a voice and without restoration the plug-in passes the original through unchanged. Timing is never altered: every frame of the result belongs to the same frame of the source.";
    if (theirs)
        text = "Latency " + juce::String (juce::roundToInt (ms)) + " ms, reported to the host" + (state.chunk > 0 ? ": " + juce::String (state.chunk * 10) + " ms are made at a time, " + juce::String (juce::roundToInt (s[Param::RvcCrossfade])) + " ms are heard ahead, and the rest is the time for the work" : juce::String()) + ". "
               + (at ? "This computer works " + juce::String (juce::roundToInt (100.0 * state.load)) + " % of the time" + (state.missed > 0 ? "; " + juce::String ((double) state.missed / juce::jmax (1.0, feed.sampleRate()), 2) + " s came too late and stayed silent." : juce::String ("."))
                  : state.what == Natural::Failed ? state.problem : juce::String ("The voice is being opened; until then there is silence."));
    else if (natural && ! processor.wantsNatural())
        text = "Choose a voice, or switch the restoration on. Until then the original passes through unchanged. At work the natural engine makes " + rows (size.chunk) + " at a time and hears " + rows (size.ahead) + " ahead; the latency is that and the time that the graphics card needs.";
    else if (natural)
        text = "Latency " + juce::String (juce::roundToInt (ms)) + " ms, reported to the host: " + rows (size.chunk) + " are made at a time, " + rows (size.ahead) + " are heard ahead, and the rest is the time for the work. "
               + (at ? "This computer works " + juce::String (juce::roundToInt (100.0 * state.load)) + " % of the time" + (state.missed > 0 ? "; " + juce::String ((double) state.missed / juce::jmax (1.0, feed.sampleRate()), 1) + " s came too late and stayed silent." : juce::String ("."))
               : state.what == Natural::Failed ? state.problem
                                          : juce::String (nets ? "The networks are being opened; until then the light engine is heard, just as late." : "The networks are being opened; until then there is silence."));
    else if (! nets)
        text = "This build has no trained networks yet: the original is passed through. " + text;
    g.drawFittedText (text, r.reduced (4.0f, 2.0f).toNearestInt(), juce::Justification::centredLeft, 3);
}

// ---- restoration ------------------------------------------------------------------------------------------

RestoreView::RestoreView (ZygoteVoiceProcessor& p, const SignalFeed& f)
    : processor (p),
      feed (f),
      on (p.getValueTreeState(), Param::RestoreOn, "RESTORATION", colourOf (Section::Restoration)),
      same (p.getValueTreeState(), Param::SamePerson, "SAME PERSON", colourOf (Section::Restoration)),
      amount (p.getValueTreeState(), Param::Restore, colourOf (Section::Restoration)),
      lost (p.getValueTreeState(), Param::Lost, colourOf (Section::Restoration)),
      enhance (p.getValueTreeState(), Param::Enhance, colourOf (Section::Restoration))
{
    setTitle ("Restore");
    for (auto* c : std::initializer_list<juce::Component*> { &on, &same, &amount, &lost, &enhance })
        addAndMakeVisible (c);
    if (! p.getNetworks().ready()) // these two belong to the light engine
        for (auto* c : { &lost, &enhance })
            c->setVisible (false);
}

void RestoreView::resized()
{
    auto r = getLocalBounds().reduced (14, 12);
    auto side = r.removeFromLeft (r.getWidth() * 40 / 100);
    r.removeFromLeft (12);
    picture = r;
    auto top = side.removeFromTop (34);
    on.setBounds (top.removeFromLeft (top.getWidth() / 2 - 4));
    top.removeFromLeft (8);
    same.setBounds (top);
    side.removeFromTop (10);
    auto knobs = side.removeFromTop (juce::jlimit (96, 140, side.getHeight() / 2));
    const int w = knobs.getWidth() / 3;
    amount.setBounds (knobs.removeFromLeft (w));
    lost.setBounds (knobs.removeFromLeft (w));
    enhance.setBounds (knobs);
    side.removeFromTop (8);
    words = side;
}

void RestoreView::paint (juce::Graphics& g)
{
    const auto& t = feed.telemetry();
    const auto& f = t.frame;
    const auto s = processor.readSettings();
    const bool nets = processor.getNetworks().canMend(), lean = ! processor.getNetworks().ready();
    juce::String text;
    if (! nets && ! lean)
        text << "This build has no network for the restoration yet: only ENHANCE works. ";
    const bool natural = lean || (processor.wantsNatural() && processor.getNaturalState().what != voices::LiveNatural::State::Failed);
    for (auto* k : { &amount, &lost, &enhance })
        if (const float a = natural ? 0.35f : 1.0f; ! lean && std::abs (k->getAlpha() - a) > 0.01f)
            k->setAlpha (a);
    if (natural && ! s.on (Param::RestoreOn))
        text = "Says a badly recorded voice anew, as it would have sounded in a studio: live, and with the text in its hand on the FILE page. It can be used alone or before the voice change. Faithful / Clean counts for files: how much of the recording stays.";
    else if (natural)
        text = s.on (Param::ConvertOn) && processor.getVoice (Slot::TargetA).id.isNotEmpty() ? juce::String ("The natural engine hears you through the damage of the recording, and says everything anew in the other voice.")
               : s.on (Param::SamePerson) ? juce::String ("The natural engine says everything anew in your own voice, as it is in the good recordings of Target A.")
               : juce::String ("The natural engine says everything anew in your own voice, which it gets to know in the first ten seconds. If you have made a voice of your good recordings, choose it as Target A and switch SAME PERSON on: that is better, and there is no waiting.");
    else if (! t.restoring)
        text << "Repairs a voice that was recorded badly, then hands it to the voice change. Both can be used alone. Noise and room stay as they are: clean them first.";
    else
    {
        text << (f.edge <= 0.0 ? juce::String ("Listening to the recording.") : f.edge > 15000.0 ? juce::String ("The recording reaches up to the highest bands.") : "The recording ends at about " + hertz (f.edge) + ".");
        if (s.on (Param::SamePerson))
            text << (t.voice ? " " + processor.getVoice (Slot::TargetA).name + " fills in what is missing." : juce::String (" Choose your own voice as Target A."));
    }
    g.setFont (font (12.5f));
    g.setColour (colours::textSecondary);
    g.drawFittedText (text, words, juce::Justification::topLeft, 7);

    auto r = picture.toFloat();
    g.setColour (colours::background.withAlpha (0.5f));
    g.fillRoundedRectangle (r, 6.0f);
    g.setColour (colours::panelEdge);
    g.drawRoundedRectangle (r.reduced (0.5f), 6.0f, 1.0f);
    r = r.reduced (10.0f, 8.0f);
    g.setColour (colours::textMuted);
    g.setFont (font (10.0f, true));
    auto title = r.removeFromTop (14.0f);
    g.drawText (natural ? "THE RECORDING AND WHAT IS MADE OF IT, LAST SECONDS" : "WHAT THE RESTORATION ADDS, LAST SECONDS", title, juce::Justification::centredLeft);
    g.setColour (colourOf (Section::Restoration));
    g.drawText (natural ? "RESULT" : "HARMONICS", title.removeFromRight (74.0f), juce::Justification::centredRight);
    g.setColour (colours::metalLight.withAlpha (0.7f));
    g.drawText (natural ? "RECORDING" : "BREATH", title.removeFromRight (66.0f), juce::Justification::centredRight);
    if (natural)
        return paintMeanSpectra (g, r, feed, colours::metalLight.withAlpha (0.6f), colourOf (Section::Restoration), t.restoring);
    const auto& axis = voice::bandAxis();
    const auto x = [&r] (double hz) { return r.getX() + r.getWidth() * (float) (std::log (hz / 60.0) / std::log (20000.0 / 60.0)); };
    const float highest = 40.0f; // of 60 dB
    const auto y = [&r, highest] (float db) { return r.getY() + (r.getHeight() - 14.0f) * juce::jlimit (0.0f, 1.0f, (highest - db) / 60.0f); };
    g.setFont (font (9.5f));
    for (const int hz : { 100, 200, 500, 1000, 2000, 5000, 10000 })
    {
        g.setColour (colours::panelEdge.withAlpha (0.6f));
        g.drawVerticalLine (juce::roundToInt (x (hz)), r.getY(), r.getBottom() - 14.0f);
        g.setColour (colours::textMuted);
        g.drawText (hz >= 1000 ? juce::String (hz / 1000) + "k" : juce::String (hz), juce::Rectangle<float> (x (hz) - 12.0f, r.getBottom() - 13.0f, 24.0f, 12.0f), juce::Justification::centred);
    }
    for (int db = 30; db >= -10; db -= 10)
    {
        g.setColour (colours::panelEdge.withAlpha (db == 0 ? 1.0f : 0.5f));
        g.drawHorizontalLine (juce::roundToInt (y ((float) db)), r.getX(), r.getRight());
        g.setColour (colours::textMuted);
        g.drawText ((db > 0 ? "+" : "") + juce::String (db), juce::Rectangle<float> (r.getX() + 2.0f, y ((float) db) - 12.0f, 30.0f, 12.0f), juce::Justification::centredLeft);
    }
    if (! t.restoring)
        return;
    if (f.edge > 0.0 && f.edge < 15000.0) // from here on the recording has nothing
    {
        g.setColour (colourOf (Section::Restoration).withAlpha (0.08f));
        g.fillRect (juce::Rectangle<float>::leftTopRightBottom (x (f.edge), r.getY(), r.getRight(), r.getBottom() - 14.0f));
    }
    for (int part = 1; part >= 0; --part)
    {
        juce::Path p;
        for (int b = 0; b < voice::kBands; ++b)
        {
            const float px = x (axis.centre[(std::size_t) b]), py = y (f.correction[(std::size_t) (b + part * voice::kBands)]);
            b == 0 ? p.startNewSubPath (px, py) : p.lineTo (px, py);
        }
        g.setColour (part == 0 ? colourOf (Section::Restoration) : colours::metalLight.withAlpha (0.6f));
        g.strokePath (p, juce::PathStrokeType (part == 0 ? 2.2f : 1.3f, juce::PathStrokeType::curved));
    }
}

// ---- file -------------------------------------------------------------------------------------------------

FileView::FileView (ZygoteVoiceProcessor& p) : processor (p), store (p.getLargeStore())
{
    setTitle ("File");
    chooseButton.setTooltip ("Choose one sound file or several, or drop files or a whole folder here. Several are converted one after the other.");
    startButton.setTooltip ("Converts the whole file with the engine chosen below, with the voices and settings of the plug-in.");
    showButton.setTooltip ("Opens the folder of the result. You can also drag the result from here into your project.");
    chooseButton.onClick = [this] { choose(); };
    startButton.onClick = [this] { start(); };
    said.setMultiLine (true, true);
    said.setReturnKeyStartsNewLine (true);
    said.setScrollbarsShown (true);
    said.setFont (font (14.0f));
    said.setTitle ("What is said in the recording");
    said.setColour (juce::TextEditor::backgroundColourId, colours::background.withAlpha (0.8f));
    said.setTooltip ("What is said in the recording, for the restoration. Orange words are doubtful: listen, and correct them. What you write counts as certain and is looked for in the sound when you convert.");
    said.onTextChange = [this] {
        if (filling)
            return;
        processor.getSpokenText().text = said.getText();
        said.setColour (juce::TextEditor::textColourId, colours::accent); // what comes from the user
        refresh();
    };
    readButton.setTooltip ("Whisper large writes down what is said in the file. This happens by itself when you convert; do it before to read and correct the words.");
    readButton.onClick = [this] { start (true); };
    rightButton.setTooltip ("You have read all the words and they are right: the restoration may rely on every one of them.");
    rightButton.setClickingTogglesState (true);
    rightButton.setColour (juce::TextButton::buttonOnColourId, colours::good);
    rightButton.setColour (juce::TextButton::textColourOnId, colours::background);
    rightButton.onClick = [this] { processor.getSpokenText().right = rightButton.getToggleState(); };
    tongue.setTooltip ("The language of the recording.");
    static constexpr std::pair<const char*, const char*> kTongues[] { { "", "As it sounds" }, { "it", "Italian" }, { "en", "English" }, { "es", "Spanish" }, { "fr", "French" }, { "de", "German" }, { "pt", "Portuguese" }, { "nl", "Dutch" }, { "pl", "Polish" }, { "ro", "Romanian" }, { "ru", "Russian" }, { "tr", "Turkish" }, { "ja", "Japanese" }, { "ko", "Korean" }, { "zh", "Chinese" } };
    for (const auto& [code, name] : kTongues)
    {
        tongue.addItem (name, tongue.getNumItems() + 1);
        if (store.language() == code)
            tongue.setSelectedId (tongue.getNumItems(), juce::dontSendNotification);
    }
    tongue.onChange = [this] { store.setLanguage (kTongues[(std::size_t) juce::jlimit (0, (int) std::size (kTongues) - 1, tongue.getSelectedId() - 1)].first); };
    for (auto* c : std::initializer_list<juce::Component*> { &said, &tongue, &readButton, &rightButton })
        addChildComponent (c);
    showButton.onClick = [this] { output.revealToUser(); };
    engine.addItem ("Natural engine", (int) networks::LargeStore::Natural + 1);
    engine.addItemList ({ "Light engine", "Large engine", "RVC / Applio voice" }, 1);
    engine.setTooltip ("Natural: the voice itself says or sings it, copied from its recordings. Light: your recording, recoloured. Large: the light engine works out what every moment should become, "
                       "then every sound is made anew. RVC / Applio voice: a voice that you have trained with RVC or Applio speaks in place of ours; it is chosen and set on the RVC page.");
    engine.setSelectedId ((int) store.engine() + 1, juce::dontSendNotification);
    engine.onChange = [this] {
        store.setEngine ((networks::LargeStore::Engine) (engine.getSelectedId() - 1));
        asking = -1;
        resized();
        refresh();
        repaint();
    };
    rvcButton.setTooltip ("There you add and choose voices of RVC and Applio, load their networks and find all of their settings.");
    rvcButton.onClick = [this] { if (onRvc) onRvc(); };
    addChildComponent (rvcButton);
    for (const auto& k : voices::SoundWriter::kinds())
        kind.addItem (k.toUpperCase(), kind.getNumItems() + 1);
    kind.setTooltip ("What is written: WAV and FLAC with 24 bits, OGG Vorbis, or MP3 and M4A with the encoders of Windows.");
    kind.setTitle ("Format of the result");
    kind.setSelectedId (juce::jmax (0, voices::SoundWriter::kinds().indexOf (store.option ("kind"))) + 1, juce::dontSendNotification);
    kind.onChange = [this] { store.setOption ("kind", voices::SoundWriter::kinds()[kind.getSelectedId() - 1]); };
    place.setTooltip ("Where the results go: beside the originals, or into one folder.");
    place.onClick = [this] { choosePlace(); };
    addAndMakeVisible (kind);
    addAndMakeVisible (place);
    for (const auto& c : store.cards())
        device.addItem (juce::String (c.name) + ", " + juce::String (juce::roundToInt (c.memory / 1073741824.0)) + " GB", c.index + 2);
    device.addItem ("Processor", 1);
    device.setTooltip ("Where the big networks run. Any graphics card with DirectX 12 will do; the processor works too, but is much slower.");
    device.setSelectedId (store.card() + 2, juce::dontSendNotification);
    device.onChange = [this] { store.setCard (device.getSelectedId() - 2); repaint(); };
    for (int i = 0; i < (int) store.items().size(); ++i)
    {
        auto& r = *rows.emplace_back (std::make_unique<Row>());
        r.load.onClick = [this, i] { askOrLoad (i); };
        r.own.setTooltip ("You have loaded the official file yourself: choose it here. Only the official file is accepted.");
        r.own.onClick = [this, i] {
            asking = -1;
            chooser = std::make_unique<juce::FileChooser> ("Official file " + juce::String (store.items()[(std::size_t) i].recipe.file), juce::File());
            chooser->launchAsync (juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles, [this, i] (const juce::FileChooser& c) {
                if (c.getResult() != juce::File())
                    store.install (i, c.getResult());
            });
        };
        r.page.setTooltip ("Opens the page of its authors in your browser.");
        r.page.onClick = [this, i] { juce::URL (juce::String (store.items()[(std::size_t) i].recipe.page)).launchInDefaultBrowser(); };
        for (auto* c : { &r.load, &r.own, &r.page })
            addChildComponent (c);
    }
    everything.setTooltip ("All networks of this engine that are still missing, one after the other. First you see what is loaded, from where, how much and under which licence.");
    everything.onClick = [this] {
        if (asking == kEverything)
        {
            asking = -1;
            store.downloadAll (store.engine());
        }
        else
            asking = kEverything;
        refresh();
        repaint();
    };
    for (auto* c : std::initializer_list<juce::Component*> { &chooseButton, &startButton, &showButton, &engine, &device })
        addAndMakeVisible (c);
    addChildComponent (everything);
    store.addChangeListener (this);
    processor.getRenderer().onFinished = [this] (const juce::Result& r, const juce::File& f) { finished (r, f); };
    if (const auto& last = processor.getSpokenText(); last.isOf (last.file)) // the window was closed, or the session comes back
        filesDropped ({ last.file.getFullPathName() }, 0, 0);
}

FileView::~FileView()
{
    store.removeChangeListener (this);
    processor.getRenderer().onFinished = nullptr;
}

void FileView::finished (const juce::Result& r, const juce::File& f)
{
    wrong = r.failed();
    if (r.wasOk() && f == juce::File()) // only the words
    {
        message = "These are the words. Orange ones are doubtful: listen, correct them, then convert.";
        refresh();
        repaint();
        return;
    }
    const bool stopped = r.failed() && r.getErrorMessage() == "Stopped.";
    if (r.wasOk())
    {
        output = f;
        outputs.add (f.getFullPathName());
        if (store.engine() != networks::LargeStore::Light && store.ready())
            store.remember (store.card(), processor.getRenderer().getCost());
    }
    else if (! stopped && at < inputs.size())
        failures.add (inputs[at].getFileName() + ": " + r.getErrorMessage());
    if (! stopped && ++at < inputs.size() && startOne (false))
        return;
    const auto many = juce::String (outputs.size()) + " of " + juce::String ((int) inputs.size()) + " files";
    if (inputs.size() < 2)
        message = r.wasOk() ? "Finished: " + f.getFileName() + ". Drag it from here into your project." : r.getErrorMessage();
    else
        message = (stopped ? "Stopped: " + many + " are finished." : "Finished: " + many + ".") + (failures.isEmpty() ? juce::String() : " " + failures.joinIntoString (" "));
    wrong = ! failures.isEmpty() || stopped;
    refresh();
    repaint();
}

bool FileView::wantsWords() const { return store.engine() == networks::LargeStore::Natural && inputs.size() < 2 && processor.readSettings().on (Param::RestoreOn); }

/** The words as they are known now, the doubtful ones in another colour. */
void FileView::showWords()
{
    const juce::ScopedValueSetter<bool> quiet (filling, true);
    const auto& t = processor.getSpokenText();
    said.clear();
    if (t.isAhead() && ! t.right)
    {
        said.setColour (juce::TextEditor::textColourId, colours::textPrimary);
        said.setText (t.text, false);
    }
    else
        for (const auto& w : t.script.words)
        {
            said.setColour (juce::TextEditor::textColourId, w.sure >= 1.0f ? colours::accent : w.sure < 0.5f ? colourOf (Section::Performance) : colours::textPrimary);
            said.insertTextAtCaret (juce::String::fromUTF8 (w.text.c_str()) + " ");
        }
    said.moveCaretToTop (false);
    rightButton.setToggleState (t.right, juce::dontSendNotification);
}

void FileView::followEngine()
{
    engine.setSelectedId ((int) store.engine() + 1, juce::dontSendNotification);
    asking = -1;
    resized();
    refresh();
    repaint();
}

void FileView::choosePlace()
{
    const juce::File now (store.option ("outputFolder"));
    juce::PopupMenu m;
    m.addItem (1, "Beside the originals", true, store.option ("outputFolder").isEmpty());
    if (store.option ("outputFolder").isNotEmpty())
        m.addItem (2, now.getFullPathName(), true, true);
    m.addItem (3, "Another folder...");
    m.showMenuAsync (juce::PopupMenu::Options().withTargetComponent (&place), [safe = juce::Component::SafePointer<FileView> (this), now] (int result) {
        if (safe == nullptr)
            return;
        if (result == 1)
            safe->store.setOption ("outputFolder", {});
        if (result == 3)
        {
            safe->chooser = std::make_unique<juce::FileChooser> ("Folder for the results", now);
            safe->chooser->launchAsync (juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectDirectories, [safe] (const juce::FileChooser& c) {
                if (safe != nullptr && c.getResult().isDirectory())
                    safe->store.setOption ("outputFolder", c.getResult().getFullPathName());
                if (safe != nullptr)
                    safe->refresh();
            });
        }
        safe->refresh();
    });
}

juce::String FileView::nameOfInputs() const
{
    return inputs.empty() ? juce::String ("Drop recordings here, or a folder") : inputs.front().getFileName() + (inputs.size() > 1 ? " and " + juce::String ((int) inputs.size() - 1) + " more" : juce::String());
}

void FileView::changeListenerCallback (juce::ChangeBroadcaster*)
{
    device.setSelectedId (store.card() + 2, juce::dontSendNotification);
    refresh();
    repaint();
}

void FileView::askOrLoad (int i)
{
    const auto& item = store.items()[(std::size_t) i];
    if (store.working() == i)
        store.cancel();
    else if (item.installed)
        store.remove (i);
    else if (asking != i)
        asking = i; // first what, from where, how much and under which licence
    else
    {
        asking = -1;
        store.download (i);
    }
    refresh();
    repaint();
}

/** How long the file at hand will take, from the last one on the same device. */
juce::String FileView::expectation() const
{
    if (inputSeconds <= 0.0 || store.engine() == networks::LargeStore::Light)
        return {};
    const double known = store.costOf (store.card());
    if (known <= 0.0)
        return store.engine() != networks::LargeStore::Natural
                   ? (store.card() < 0 ? "On the processor this takes several times as long as the file lasts." : "On a graphics card this takes a part of the time that the file lasts.")
                   : (store.card() < 0 ? "On the processor this takes many times as long as the file lasts." : "On a graphics card this takes about twice as long as the file lasts.");
    const double s = known * inputSeconds;
    return "About " + (s < 90.0 ? juce::String (juce::roundToInt (s)) + " s" : juce::String (juce::roundToInt (s / 60.0)) + " min") + ", judging by the last file.";
}

void FileView::choose()
{
    chooser = std::make_unique<juce::FileChooser> ("Voices to convert", juce::File(), "*.wav;*.aif;*.aiff;*.flac;*.ogg;*.mp3");
    chooser->launchAsync (juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles | juce::FileBrowserComponent::canSelectMultipleItems, [this] (const juce::FileChooser& c) {
        juce::StringArray names;
        for (const auto& f : c.getResults())
            names.add (f.getFullPathName());
        if (! names.isEmpty())
            filesDropped (names, 0, 0);
    });
}

namespace
{
constexpr const char* kSounds = "wav;aif;aiff;flac;ogg;mp3";
}

bool FileView::isInterestedInFileDrag (const juce::StringArray& f) { return std::any_of (f.begin(), f.end(), [] (const juce::String& n) { return juce::File (n).hasFileExtension (kSounds) || juce::File (n).isDirectory(); }); }

void FileView::filesDropped (const juce::StringArray& f, int, int)
{
    if (processor.getRenderer().isBusy())
        return;
    std::vector<juce::File> fresh;
    for (const auto& name : f)
        if (const juce::File one (name); one.isDirectory())
        {
            auto all = one.findChildFiles (juce::File::findFiles, false);
            all.sort();
            for (const auto& a : all)
                if (a.hasFileExtension (kSounds))
                    fresh.push_back (a);
        }
        else if (one.hasFileExtension (kSounds))
            fresh.push_back (one);
    if (fresh.empty())
        return;
    inputs = std::move (fresh);
    input = inputs.front();
    output = juce::File();
    outputs.clear();
    message.clear();
    juce::AudioFormatManager formats;
    formats.registerBasicFormats();
    inputSeconds = 0.0;
    for (const auto& i : inputs)
        if (const std::unique_ptr<juce::AudioFormatReader> in (formats.createReaderFor (i)); in != nullptr && in->sampleRate > 0.0)
            inputSeconds += (double) in->lengthInSamples / in->sampleRate;
    if (inputs.size() == 1)
    {
        processor.getSpokenText().follow (input);
        showWords();
    }
    refresh();
    repaint();
}

void FileView::start (bool onlyWords)
{
    auto& renderer = processor.getRenderer();
    if (renderer.isBusy())
    {
        renderer.cancel();
        return;
    }
    if (inputs.empty())
        return choose();
    at = 0;
    outputs.clear();
    failures.clear();
    startOne (onlyWords);
}

/** False: something is missing, and it is said what. */
bool FileView::startOne (bool onlyWords)
{
    auto& renderer = processor.getRenderer();
    voices::FileRenderer::Order o;
    o.input = inputs[at];
    o.parameters = processor.readSettings();
    const bool change = o.parameters.on (Param::ConvertOn), restore = o.parameters.on (Param::RestoreOn), rvc = store.engine() == networks::LargeStore::Rvc, natural = store.engine() == networks::LargeStore::Natural && (change || restore);
    auto v = change ? processor.getVoice (Slot::TargetA) : ZygoteVoiceProcessor::Chosen {};
    const auto theirs = rvc ? processor.getRvcVoice() : std::nullopt;
    const auto missing = theirs ? store.lacking (theirs, o.parameters.choice (Param::RvcFileEmbedder), (large::PitchEar) o.parameters.choice (Param::RvcFileEar), o.parameters.choice (Param::RvcFileCleanup) == (int) large::Cleanup::Speech) : std::vector<int>();
    if (theirs && ! theirs->old)
    {
        v = { theirs->id, theirs->name, {} };
        auto r = std::make_shared<voices::FileRenderer::Order::Rvc>();
        r->voice = store.forEngine (*theirs, o.parameters.choice (Param::RvcFileEmbedder));
        r->follow (o.parameters);
        o.rvc = std::move (r);
    }
    const auto folder = juce::File (store.option ("outputFolder")).isDirectory() ? juce::File (store.option ("outputFolder")) : o.input.getParentDirectory();
    o.output = folder.getChildFile (o.input.getFileNameWithoutExtension() + " - " + juce::File::createLegalFileName (v.name.isNotEmpty() ? v.name : restore ? "restored" : "converted") + "." + voices::SoundWriter::kinds()[juce::jmax (0, kind.getSelectedId() - 1)])
                   .getNonexistentSibling (true);
    for (int s = 0; s < voice::VoiceEngine::kSlots; ++s)
        o.voices[(std::size_t) s] = processor.getVoiceSet ((Slot) s);
    o.setups = processor.getNetworks().setups();
    o.voiceName = v.name;
    o.voiceId = v.id;
    o.large = store.engine() == networks::LargeStore::Large;
    o.nets = store.setup();
    if (const auto* e = natural && change ? processor.getLibrary().find (v.id) : nullptr)
        o.natural = e->file;
    o.himself = natural && ! change;
    o.text.scribe = (natural || rvc) && restore && store.canWrite();
    o.text.only = onlyWords;
    o.text.language = store.language();
    if (! onlyWords && inputs.size() == 1)
        o.text.known = processor.getSpokenText();
    wrong = false;
    message.clear();
    if (onlyWords)
        renderer.start (std::move (o));
    else if (rvc && (o.rvc == nullptr || ! missing.empty()))
    {
        wrong = true;
        message = ! theirs ? juce::String ("Choose a voice of RVC or Applio first: page RVC.") : theirs->old ? theirs->about() : juce::String ("This voice needs networks that are not installed with these settings: page RVC.");
    }
    else if (natural && ((o.natural == juce::File() && ! o.himself) || ! store.ready()))
    {
        wrong = true;
        message = store.ready() ? "Choose a target voice first, or switch the voice change off to have the recording mended by its own voice." : "The natural engine needs its networks: load them on the right first.";
    }
    else if (! rvc && ! restore && (! change || o.voices[0] == nullptr))
    {
        wrong = true;
        message = processor.getNetworks().ready() ? "Choose a target voice first, or switch on the restoration." : "This build has no trained networks yet.";
    }
    else if (o.large && ! store.ready())
    {
        wrong = true;
        message = "The large engine needs BigVGAN: load it on the right first.";
    }
    else
        renderer.start (std::move (o));
    refresh();
    repaint();
    return ! wrong;
}

void FileView::refresh()
{
    auto& renderer = processor.getRenderer();
    if (const auto t = renderer.takeText(); t != nullptr && t->isOf (input))
    {
        processor.getSpokenText() = *t;
        if (t->problem.isNotEmpty())
            message << " It was made without its words: " << t->problem;
        showWords();
    }
    if (const bool words = wantsWords() && store.canWrite(); words != wordsShown)
    {
        wordsShown = words;
        for (auto* c : std::initializer_list<juce::Component*> { &said, &tongue, &readButton, &rightButton })
            c->setVisible (words);
        resized();
        repaint();
    }
    said.setReadOnly (renderer.isBusy());
    readButton.setEnabled (! renderer.isBusy() && input != juce::File());
    rightButton.setEnabled (! renderer.isBusy() && processor.getSpokenText().text.isNotEmpty());
    startButton.setButtonText (renderer.isBusy() ? "STOP" : "CONVERT");
    startButton.setEnabled (! inputs.empty());
    chooseButton.setEnabled (! renderer.isBusy());
    {
        const juce::File folder (store.option ("outputFolder"));
        const bool set = store.option ("outputFolder").isNotEmpty();
        place.setButtonText (set ? "IN " + folder.getFileName() : juce::String ("SAME FOLDER"));
    }
    showButton.setEnabled (output.existsAsFile());
    const auto which = store.engine();
    const bool rvc = which == networks::LargeStore::Rvc, busy = store.working() >= 0;
    device.setVisible (which != networks::LargeStore::Light);
    rvcButton.setVisible (rvc);
    const auto lacking = rvc ? std::vector<int>() : store.missing (which);
    double bytes = 0.0;
    for (const int i : lacking)
        bytes += (double) store.items()[(std::size_t) i].recipe.bytes;
    everything.setVisible (lacking.size() > 1 && ! busy);
    everything.setButtonText (asking == kEverything ? "YES, LOAD " + juce::String (bytes / 1.0e9, 1) + " GB" : juce::String ("LOAD EVERYTHING..."));
    for (std::size_t i = 0; i < rows.size(); ++i)
    {
        const auto& item = store.items()[i];
        const bool large = ! rvc && item.role[(std::size_t) which] > 0;
        auto& r = *rows[i];
        const bool here = store.working() == (int) i, free = store.working() < 0;
        r.load.setVisible (large && (here || item.installed || item.mayDownload));
        r.load.setButtonText (here ? "STOP" : item.installed ? "REMOVE" : asking == (int) i ? "YES, LOAD " + juce::String (juce::roundToInt (item.recipe.bytes / 1.0e6)) + " MB" : "LOAD...");
        r.load.setEnabled (here || free);
        r.own.setVisible (large && ! item.installed && ! here);
        r.own.setEnabled (free);
        r.page.setVisible (large);
        if (here)
            repaint();
    }
    if (renderer.isBusy())
    {
        message = (inputs.size() > 1 ? juce::String ((int) at + 1) + " of " + juce::String ((int) inputs.size()) + ", " + inputs[juce::jmin (at, inputs.size() - 1)].getFileName() + "   " : juce::String ("Converting   ")) + juce::String (juce::roundToInt (100.0 * renderer.getProgress())) + " %";
        repaint();
    }
}

void FileView::mouseDrag (const juce::MouseEvent& e)
{
    if (! dragging && output.existsAsFile() && e.getDistanceFromDragStart() > 6)
    {
        dragging = true;
        juce::DragAndDropContainer::performExternalDragDropOfFiles (outputs, false, this, [this] { dragging = false; });
    }
}

void FileView::resized()
{
    auto r = getLocalBounds().reduced (14, 12);
    auto b = r.removeFromBottom (30);
    chooseButton.setBounds (b.removeFromLeft (130));
    b.removeFromLeft (6);
    startButton.setBounds (b.removeFromLeft (104));
    b.removeFromLeft (6);
    showButton.setBounds (b.removeFromLeft (112));
    b.removeFromLeft (12);
    kind.setBounds (b.removeFromLeft (76));
    b.removeFromLeft (6);
    place.setBounds (b.removeFromLeft (112));
    b.removeFromLeft (12);
    engine.setBounds (b.removeFromLeft (150));
    b.removeFromLeft (6);
    device.setBounds (b.removeFromLeft (juce::jmin (270, b.getWidth())));
    r.removeFromBottom (10);
    auto side = r.removeFromRight (r.getWidth() * 52 / 100).reduced (14, 12);
    auto words = r.withTrimmedRight (8).reduced (18, 14).withTrimmedTop (146);
    saidArea = words.toFloat();
    auto bar = words.removeFromTop (26);
    rightButton.setBounds (bar.removeFromRight (84));
    bar.removeFromRight (6);
    readButton.setBounds (bar.removeFromRight (126));
    bar.removeFromRight (6);
    tongue.setBounds (bar.removeFromRight (juce::jmin (120, bar.getWidth())));
    words.removeFromTop (6);
    said.setBounds (words);
    everything.setBounds (side.removeFromTop (24).withTrimmedBottom (2).removeFromRight (170));
    const auto which = (std::size_t) store.engine();
    rvcButton.setBounds (side.withHeight (28).withY (side.getBottom() - 30).removeFromLeft (180));
    if (store.engine() == networks::LargeStore::Rvc)
        return; // their networks are on the page RVC
    const int count = (int) std::count_if (store.items().begin(), store.items().end(), [which] (const auto& i) { return i.role[which] > 0; });
    const int h = side.getHeight() / juce::jmax (1, count);
    for (std::size_t i = 0; i < rows.size(); ++i)
    {
        auto& row = rows[i];
        if (store.items()[i].role[which] == 0)
            continue;
        auto a = side.removeFromTop (h);
        row->area = a.toFloat();
        auto c = a.removeFromBottom (32).withTrimmedBottom (6);
        row->load.setBounds (c.removeFromLeft (150));
        c.removeFromLeft (6);
        row->page.setBounds (c.removeFromLeft (64));
        c.removeFromLeft (6);
        row->own.setBounds (c.removeFromLeft (110));
    }
}

void FileView::paint (juce::Graphics& g)
{
    auto r = getLocalBounds().toFloat().reduced (14.0f, 12.0f);
    r.removeFromBottom (40.0f);
    const auto which = store.engine();
    const bool large = which != networks::LargeStore::Light, rvc = which == networks::LargeStore::Rvc;
    const auto panel = [&g] (juce::Rectangle<float> a) {
        g.setColour (colours::background.withAlpha (0.5f));
        g.fillRoundedRectangle (a, 6.0f);
        g.setColour (colours::panelEdge);
        g.drawRoundedRectangle (a.reduced (0.5f), 6.0f, 1.0f);
    };
    auto side = r;
    if (large)
    {
        side = r.removeFromRight (r.getWidth() * 0.52f);
        r.removeFromRight (8.0f);
        panel (side);
    }
    panel (r);
    auto t = r.reduced (18.0f, 14.0f);
    g.setColour (colours::textPrimary);
    g.setFont (font (16.0f, true));
    g.drawText (nameOfInputs(), t.removeFromTop (26.0f), juce::Justification::centredLeft, true);
    g.setFont (font (13.0f));
    g.setColour (colours::textSecondary);
    const auto theirs = rvc ? processor.getRvcVoice() : std::nullopt;
    const auto target = rvc ? (theirs ? theirs->name : juce::String()) : processor.getVoice (Slot::TargetA).name;
    const juce::String how = rvc ? "This voice says what the file says" + juce::String (processor.readSettings().on (Param::RestoreOn) ? ", which is mended first" : "") + ", as Applio does it. Its settings are on the RVC page under FILES; of the controls of this window only Input, Output, Mix and Match count here."
                             : which == networks::LargeStore::Natural ? juce::String ("The voice itself says or sings what the file says, copied from its recordings. Pitch Mode, Material and Transpose decide the key, Identity Similarity how far it leans towards the voice, Expression Preservation how much of your accents and crescendi comes back, Emotion Preservation how much of the height to which a mood carries your voice, Breath Preservation from 30 % on how much of your breath is put on held notes, Volume Envelope below 100 % how much of your loudness lies on it all. With Restoration on and Voice Change off a bad recording is mended by its own voice; Faithful / Clean says how far the old sound is believed where it is still good.")
                             : large ? "The settings below work out what every moment should become, in High quality; then BigVGAN makes all of the sound anew. Natural Texture brings back the grain of your performance."
                                   : "The whole file is converted in High quality with the settings below: your recording, recoloured.";
    const bool changing = processor.readSettings().on (Param::ConvertOn);
    if (wordsShown)
        g.drawFittedText ((changing ? "Target: " + (target.isEmpty() ? juce::String ("none") : target) + ". The recording is mended first, then it changes its voice." : juce::String ("The recording is mended by its own voice."))
                              + " The restoration hears better when it is told what is said: the words below. The result says about itself how it was made.",
                          t.removeFromTop (54.0f).toNearestInt(), juce::Justification::topLeft, 4);
    else
        g.drawFittedText ("Target: " + (target.isEmpty() ? juce::String ("none") : target) + ". " + how + " The result says about itself that the voice was converted: a statement in its metadata, for people and for machines. A bounce in a DAW does not keep such metadata.",
                          t.removeFromTop (large ? 104.0f : 54.0f).toNearestInt(), juce::Justification::topLeft, large ? 7 : 3);
    if (const auto e = expectation(); e.isNotEmpty())
        g.drawFittedText (e, t.removeFromTop (20.0f).toNearestInt(), juce::Justification::centredLeft, 1);
    g.setColour (wrong ? colours::warning : colours::good);
    g.setFont (font (14.0f, true));
    g.drawFittedText (message, t.removeFromTop (inputs.size() > 1 ? 74.0f : 40.0f).toNearestInt(), juce::Justification::centredLeft, inputs.size() > 1 ? 4 : 2);
    if (wordsShown)
    {
        g.setColour (colours::textPrimary);
        g.setFont (font (13.0f, true));
        g.drawText ("WHAT IS SAID", saidArea.withHeight (26.0f), juce::Justification::centredLeft, true);
    }
    if (! large)
        return;
    auto s = side.reduced (14.0f, 12.0f);
    g.setColour (colours::textPrimary);
    g.setFont (font (13.5f, true));
    g.drawText (rvc ? "VOICE OF RVC OR APPLIO" : "BIG NETWORKS", s.removeFromTop (20.0f), juce::Justification::centredLeft, true);
    if (rvc)
    {
        const auto p = processor.readSettings();
        const auto value = [&p] (Param q) { return params::valueText (q, p[q]); };
        s.removeFromTop (6.0f);
        g.setFont (font (14.0f, true));
        g.setColour (theirs && ! theirs->old ? colours::textPrimary : colours::warning);
        g.drawText (theirs ? theirs->name : juce::String ("No voice is chosen"), s.removeFromTop (22.0f), juce::Justification::centredLeft, true);
        g.setFont (font (12.5f));
        g.setColour (colours::textSecondary);
        if (! theirs)
        {
            g.drawFittedText ("Add the .pth that a training with RVC or Applio has left behind on the RVC page, and choose it there.", s.removeFromTop (40.0f).toNearestInt(), juce::Justification::topLeft, 2);
            return;
        }
        g.drawFittedText (theirs->about(), s.removeFromTop (20.0f).toNearestInt(), juce::Justification::topLeft, 1);
        s.removeFromTop (8.0f);
        juce::StringArray lines;
        lines.add ("Pitch " + value (Param::RvcFilePitch) + ", by " + value (Param::RvcFileEar) + (p.choice (Param::RvcFileHigh) > 0 && p.choice (Param::RvcFileEar) == 0 ? ", high notes: " + value (Param::RvcFileHigh) : juce::String()));
        lines.add (theirs->index().existsAsFile() ? "Search Feature Ratio " + value (Param::RvcFileIndex) : juce::String ("Without an index"));
        lines.add ("Volume Envelope " + value (Param::RvcFileEnvelope) + ", Protect Consonants " + value (Param::RvcFileProtect));
        if (p.on (Param::RvcFileAutotune))
            lines.add ("Autotune " + value (Param::RvcFileAutotuneAmount));
        if (p.on (Param::RvcFileProposed))
            lines.add ("Proposed Pitch " + value (Param::RvcFileProposedHz));
        if (p.on (Param::RvcFileFormant))
            lines.add ("Formants: quefrency " + value (Param::RvcFileQuefrency) + ", timbre " + value (Param::RvcFileTimbre));
        if (p.choice (Param::RvcFileCleanup) > 0)
            lines.add ("Audio Cleanup: " + value (Param::RvcFileCleanup) + ", up to " + value (Param::RvcFileCleanupDb));
        g.drawFittedText (lines.joinIntoString ("\n"), s.withTrimmedBottom (40.0f).toNearestInt(), juce::Justification::topLeft, 9);
        return;
    }
    for (std::size_t i = 0; i < rows.size(); ++i)
    {
        const auto& item = store.items()[i];
        const int role = item.role[(std::size_t) which];
        if (role == 0)
            continue;
        auto a = rows[i]->area.withTrimmedBottom (34.0f);
        const bool here = store.working() == (int) i;
        g.setColour (item.installed ? colours::good : role == 2 ? colours::warning : colours::textMuted);
        g.fillEllipse (a.getX(), a.getY() + 5.0f, 8.0f, 8.0f);
        a.removeFromLeft (16.0f);
        g.setColour (colours::textPrimary);
        g.setFont (font (13.0f, true));
        g.drawText (item.title + (item.installed ? "   installed" : role == 2 ? "   needed" : "   recommended"), a.removeFromTop (18.0f), juce::Justification::centredLeft, true);
        juce::String text = item.purpose;
        g.setColour (colours::textSecondary);
        if (here)
            text = store.activity();
        else if (item.problem.isNotEmpty())
        {
            text = item.problem;
            g.setColour (colours::warning);
        }
        else if (asking == (int) i || (asking == kEverything && ! item.installed && item.mayDownload))
            text = juce::String (item.recipe.file) + ", " + juce::String (juce::roundToInt (item.recipe.bytes / 1.0e6)) + " MB, licence " + juce::String (item.recipe.licence) + ", from " + juce::URL (juce::String (item.recipe.page)).getDomain()
                   + juce::URL (juce::String (item.recipe.page)).getSubPath (false).replace ("%2F", "/").replaceFirstOccurrenceOf ("", "/") + ". Its fingerprint is checked before anything is used.";
        else if (! item.installed && item.recipe.url.rfind ("https://", 0) != 0)
            text << " Not published yet: choose " << juce::String (item.recipe.file) << " with FROM FILE.";
        else if (! item.installed && ! item.mayDownload)
            text << " Its authors state no licence, so this plug-in does not load it for you: get " << juce::String (item.recipe.file) << " from its page, then choose FROM FILE.";
        g.setFont (font (12.0f));
        g.drawFittedText (text, a.toNearestInt(), juce::Justification::topLeft, 3);
    }
}

// ---- networks ---------------------------------------------------------------------------------------------

NetworksView::NetworksView (ZygoteVoiceProcessor& p)
{
    setTitle ("Networks");
    text.setMultiLine (true, true);
    text.setReadOnly (true);
    text.setCaretVisible (false);
    text.setFont (font (13.5f));
    text.setColour (juce::TextEditor::backgroundColourId, colours::background.withAlpha (0.5f));
    addAndMakeVisible (text);
    const auto& n = p.getNetworks();
    juce::String t;
    t << "The natural engine, and voices of RVC and Applio, live and for files. Everything runs on this computer and nothing is sent anywhere. A network is loaded with a button on the FILE page or the RVC page, checked by its fingerprint, and tried before it is used. They lie in " << networks::LargeStore::folder().getFullPathName() << "\n\n";
    for (const auto& i : p.getLargeStore().items())
        t << i.title << (i.installed ? "   installed\n   " : "   not installed\n   ") << i.purpose << "\n   " << juce::String (i.recipe.licence) << "\n\n";
    if (n.ready())
        t << "The light engine. Its networks were trained for this plug-in and run on the processor. Before one is used, the frames stored in its file are worked out again and have to come out as in training.\n\n";
    for (const auto& e : n.entries())
    {
        const auto j = juce::JSON::parse (e.description);
        t << e.file << "   " << juce::String (e.bytes / 1048576.0, 1) << " MB\n";
        if (e.problem.isNotEmpty())
            t << "   " << e.problem << "\n";
        else if (j.isObject())
        {
            t << "   " << (j["kind"].toString() == "core" ? "Core: content and performance to the envelopes of a voice" : "Listener: what is said, from the analysis of the plug-in") << "\n";
            t << "   width " << j["width"].toString() << ", blocks " << (j["ahead"].isArray() ? j["ahead"].size() : 0);
            if (j["info"].isObject())
                t << ", trained " << j["info"]["minutes"].toString() << " min, " << j["info"]["steps"].toString() << " steps";
            t << "\n";
        }
        t << "\n";
    }
    text.setText (t, false);
}
} // namespace zygote::ui
