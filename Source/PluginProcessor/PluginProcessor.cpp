#include "PluginProcessor/PluginProcessor.h"

#include "PluginEditor/PluginEditor.h"

namespace zygote
{
namespace
{
const juce::Identifier kVoicesType { "VOICES" }, kProfileType { "SOURCE_PROFILE" };
const juce::Identifier kPerformerType { "PERFORMER" };
constexpr const char* kSlotNames[] = { "targetA", "targetB", "second" };
constexpr double kCaptureSeconds = 300.0;
constexpr float kLearnSeconds = 8.0f;
constexpr double kOpeningSeconds = 180.0; // a host that renders without a clock waits so long for the natural engine
}

ZygoteVoiceProcessor::ZygoteVoiceProcessor()
    : AudioProcessor (BusesProperties()
                          .withInput ("Input", juce::AudioChannelSet::stereo(), true)
                          .withOutput ("Output", juce::AudioChannelSet::stereo(), true)),
      state (*this, nullptr, "ZYGOTE_VOICE_STATE", params::createParameterLayout()),
      history (*this, [] (const juce::String& pid) { return params::isMonitoringParameter (pid); },
               [] (const juce::String& pid) { return params::isExcludedFromPresets (pid); }),
      reader (state)
{
    bypassParameter = dynamic_cast<juce::AudioParameterBool*> (state.getParameter (params::idOf (voice::Param::Bypass)));
    jassert (bypassParameter != nullptr);
    history.getContext = [this] { return getPresetManager().getCurrentName(); };
    history.setContext = [this] (const juce::String& name) { getPresetManager().setCurrentName (name); };
    audioIn.assign ((std::size_t) kAudioCapacity, 0.0f);
    audioOut.assign ((std::size_t) kAudioCapacity, 0.0f);
    maker.onFinished = [this] (const juce::Result&, const juce::File&) {
        library.refresh();
        // A voice that had to be fitted again is chosen as soon as it is ready.
        for (int s = 0; s < voice::VoiceEngine::kSlots; ++s)
            if (chosen[(std::size_t) s].id.isNotEmpty() && sets[(std::size_t) s] == nullptr)
                loadVoice ((voice::VoiceEngine::Slot) s);
        refitting.clear();
        ++voiceGeneration;
    };
    chooseRvcVoice (large->lastVoice());
    startTimerHz (15);
}

ZygoteVoiceProcessor::~ZygoteVoiceProcessor() { stopTimer(); }

bool ZygoteVoiceProcessor::isBusesLayoutSupported (const BusesLayout& layouts) const
{
    const auto& in = layouts.getMainInputChannelSet();
    const auto& out = layouts.getMainOutputChannelSet();
    const auto mono = juce::AudioChannelSet::mono(), stereo = juce::AudioChannelSet::stereo();
    return (in == stereo && out == stereo) || (in == mono && (out == mono || out == stereo));
}

void ZygoteVoiceProcessor::prepareToPlay (double sampleRate, int maximumExpectedSamplesPerBlock)
{
    const int block = juce::jmax (1, maximumExpectedSamplesPerBlock);
    monoInput.assign ((std::size_t) block, 0.0f);
    reader.read (current);
    engine.setParameters (current);
    engine.prepare (sampleRate, block, nets->setups());
    audioFifo.reset();
    natural.prepare (sampleRate, block, isNonRealtime());
    beside.setSize (2, block, false, false, true);
    for (auto& b : behind)
        b.prepare ((int) (voices::LiveNatural::kLongest * sampleRate));
    behindFade.fill (1 << 20);
    behindBefore = 0;
    updateNatural();
    if (isNonRealtime() && natural.isWanted())
        natural.waitUntilSettled (kOpeningSeconds);
    promised = natural.isWanted();
    engineLatency.store (promised ? natural.latency() : engine.latency());
    setLatencySamples (engineLatency.load());
}

void ZygoteVoiceProcessor::reset()
{
    engine.reset();
    natural.reset();
}

void ZygoteVoiceProcessor::processBlock (juce::AudioBuffer<float>& buffer, juce::MidiBuffer&)
{
    juce::ScopedNoDenormals noDenormals;
    const int n = buffer.getNumSamples();
    const int numIn = getMainBusNumInputChannels(), numOut = getMainBusNumOutputChannels();
    if (n <= 0 || numIn <= 0 || numOut <= 0)
        return;
    const int step = (int) monoInput.size();
    if (n > step)
    {
        // A host that exceeds its announced block size: process in pieces of the prepared size.
        for (int offset = 0; offset < n && step > 0; offset += step)
        {
            juce::AudioBuffer<float> view (buffer.getArrayOfWritePointers(), buffer.getNumChannels(), offset, juce::jmin (step, n - offset));
            juce::MidiBuffer none;
            processBlock (view, none);
        }
        return;
    }
    if (numIn == 1 && numOut == 2)
        buffer.copyFrom (1, 0, buffer, 0, 0, n);
    const int channels = juce::jmin (numOut, 2);

    juce::FloatVectorOperations::copy (monoInput.data(), buffer.getReadPointer (0), n);
    if (channels == 2)
    {
        juce::FloatVectorOperations::add (monoInput.data(), buffer.getReadPointer (1), n);
        juce::FloatVectorOperations::multiply (monoInput.data(), 0.5f, n);
    }
    if (capturing.load (std::memory_order_acquire))
    {
        const int at = captured.load (std::memory_order_relaxed), count = juce::jmin (n, capture.getNumSamples() - at);
        if (count > 0)
            capture.copyFrom (0, at, monoInput.data(), count);
        captured.store (at + juce::jmax (count, 0), std::memory_order_release);
    }

    reader.read (current);
    float* io[2] { buffer.getWritePointer (0), channels == 2 ? buffer.getWritePointer (1) : nullptr };
    process (io, channels, n);

    const bool heardNaturally = blend > 0.5f;
    const auto& t = heardNaturally ? naturalSeen : engine.telemetry();
    if (! heardNaturally)
    {
        learntOut.back() = { t.frame.normal, ! t.frame.heardSpeech, t.restoring, t.restoring ? t.frame.colour : voice::HeardColour {} };
        learntOut.publish();
        learntSeconds.store ((float) t.frame.learnt, std::memory_order_relaxed);
    }
    telemetry.back() = t;
    telemetry.back().latency = engineLatency.load (std::memory_order_relaxed);
    telemetry.publish();
    if (displayWanted.load (std::memory_order_relaxed))
    {
        int s1, n1, s2, n2;
        audioFifo.prepareToWrite (n, s1, n1, s2, n2);
        const float* l = buffer.getReadPointer (0);
        const float* r = channels == 2 ? buffer.getReadPointer (1) : l;
        const auto copy = [&] (int start, int count, int offset) {
            for (int i = 0; i < count; ++i)
            {
                audioIn[(std::size_t) (start + i)] = monoInput[(std::size_t) (offset + i)];
                audioOut[(std::size_t) (start + i)] = 0.5f * (l[offset + i] + r[offset + i]);
            }
        };
        copy (s1, n1, 0);
        copy (s2, n2, n1);
        audioFifo.finishedWrite (n1 + n2); // a full FIFO drops the rest of the block
    }
}

void ZygoteVoiceProcessor::process (float* const* io, int channels, int n) noexcept
{
    const bool patient = isNonRealtime();
    natural.listen (monoInput.data(), n, patient);
    if (patient && natural.isWanted() && ! natural.isWorking())
        natural.waitUntilSettled (kOpeningSeconds); // nobody is listening at the moment, and the file shall be right
    if (natural.isWanted() || ! patient || current.choice (voice::Param::Quality) < voice::kNumQualities)
        promised = natural.isWanted();
    const bool wanted = promised;
    const float goal = natural.isWorking() ? 1.0f : 0.0f;
    const bool naturally = goal > 0.0f || blend > 0.0f, lightly = goal < 1.0f || blend < 1.0f;
    float* other[2] { beside.getWritePointer (0), beside.getWritePointer (1) };
    double inPower = 0.0, outPower = 0.0;
    float inPeak = 0.0f, outPeak = 0.0f;
    if (naturally)
    {
        voices::LiveNatural::Levels levels;
        levels.input = juce::Decibels::decibelsToGain ((float) current.get (voice::Param::InputGain));
        levels.output = juce::Decibels::decibelsToGain ((float) current.get (voice::Param::OutputGain));
        levels.mix = (float) current.unit (voice::Param::Mix);
        levels.bypass = current.on (voice::Param::Bypass);
        const auto monitor = (voice::Monitor) current.choice (voice::Param::Monitor);
        levels.source = monitor == voice::Monitor::Source;
        levels.difference = monitor == voice::Monitor::Difference;
        for (int c = 0; c < channels; ++c)
            for (int i = 0; i < n; ++i)
                other[c][i] = std::isfinite (io[c][i]) ? juce::jlimit (-100.0f, 100.0f, io[c][i]) : 0.0f;
        natural.process (other, channels, n, levels, patient);
        for (int i = 0; i < n; ++i)
        {
            const float x = levels.input * monoInput[(std::size_t) i];
            inPower += (double) x * x;
            inPeak = juce::jmax (inPeak, std::abs (x));
        }
    }
    if (lightly)
    {
        if (lightRests) // it knows nothing of what has been meanwhile
        {
            engine.reset();
            for (auto& b : behind)
                b.reset();
            lightRests = false;
        }
        engine.setParameters (current);
        engine.process (io, channels, n);
        const int delay = wanted ? juce::jmax (0, natural.latency() - engine.latency()) : 0;
        if (delay != behind[0].getDelay())
        {
            behindBefore = behind[0].getDelay();
            behindFade.fill (0);
            for (auto& b : behind)
                b.setDelay (delay);
        }
        const float quiet = wanted && lightMute.load (std::memory_order_relaxed) ? 0.0f : 1.0f, step = (float) (1.0 / (0.02 * engine.sampleRate())), was = lightGain;
        for (int c = 0; c < channels; ++c)
        {
            behind[(std::size_t) c].processCrossfade (io[c], io[c], n, behindBefore, behindFade[(std::size_t) c], (int) (0.02 * engine.sampleRate()));
            lightGain = was;
            if (quiet < 1.0f || lightGain < 1.0f)
                for (int i = 0; i < n; ++i)
                    io[c][i] *= (lightGain += juce::jlimit (-step, step, quiet - lightGain));
        }
    }
    else
        lightRests = true;
    if (naturally)
    {
        const float step = (float) (1.0 / (0.03 * engine.sampleRate())), was = blend;
        for (int c = 0; c < channels; ++c)
        {
            blend = was;
            for (int i = 0; i < n; ++i)
            {
                blend += juce::jlimit (-step, step, goal - blend);
                io[c][i] += blend * (other[c][i] - io[c][i]);
            }
        }
        for (int i = 0; i < n; ++i)
        {
            const float y = channels > 1 ? 0.5f * (io[0][i] + io[1][i]) : io[0][i];
            outPower += (double) y * y;
            outPeak = juce::jmax (outPeak, std::abs (io[0][i]), channels > 1 ? std::abs (io[1][i]) : 0.0f);
        }
        const double fs = engine.sampleRate();
        const auto smooth = [n, fs] (float old, double power) {
            const double a = std::exp (-n / (0.1 * fs));
            return (float) voice::powerToDb (a * voice::dbToPower (old) + (1.0 - a) * power / n);
        };
        auto& s = naturalSeen;
        const bool rvc = current.choice (voice::Param::Quality) == (int) voice::Quality::Rvc;
        const float moved = rvc ? natural.getRvcTalk().moved.load (std::memory_order_relaxed) : natural.getTalk().moved.load (std::memory_order_relaxed);
        const auto fall = (float) std::exp (-n / (0.4 * fs));
        s.inputDb = smooth (s.inputDb, inPower);
        s.outputDb = smooth (s.outputDb, outPower);
        s.inputPeak = juce::jmax (inPeak, s.inputPeak * fall);
        s.outputPeak = juce::jmax (outPeak, s.outputPeak * fall);
        s.time += n;
        s.quality = current.choice (voice::Param::Quality);
        s.voice = current.on (voice::Param::ConvertOn);
        s.restoring = ! rvc && current.on (voice::Param::RestoreOn);
        s.frame.sourceF0 = natural.pitchNow() > 1.0f ? (double) natural.pitchNow() : 0.0;
        s.frame.targetF0 = s.frame.sourceF0 * std::exp2 ((double) moved / 12.0);
        s.frame.singing = s.frame.heardSinging = ! rvc && natural.getTalk().sings.load (std::memory_order_relaxed);
        s.frame.confidence = s.frame.sourceF0 > 0.0 ? 1.0f : 0.0f;
        s.frame.frame = (std::int64_t) ((double) s.time / fs * 44100.0 / 512.0);
    }
    engineLatency.store (wanted ? natural.latency() : engine.latency(), std::memory_order_relaxed);
}

int ZygoteVoiceProcessor::readAudio (float* input, float* output, int maxSamples) noexcept
{
    int s1, n1, s2, n2;
    audioFifo.prepareToRead (maxSamples, s1, n1, s2, n2);
    std::copy_n (audioIn.begin() + s1, n1, input);
    std::copy_n (audioIn.begin() + s2, n2, input + n1);
    std::copy_n (audioOut.begin() + s1, n1, output);
    std::copy_n (audioOut.begin() + s2, n2, output + n1);
    audioFifo.finishedRead (n1 + n2);
    return n1 + n2;
}

void ZygoteVoiceProcessor::tick()
{
    // The engine changes its latency on the audio thread, behind a crossfade; the host is told from here.
    const int now = engineLatency.load (std::memory_order_relaxed);
    if (now != getLatencySamples())
        setLatencySamples (now);
    engine.collect();
    updateNatural();
    // After some seconds of voice the profile of the source is fixed and saved, so that a song sounds the same every time.
    voice::KnownSource learnt;
    const bool fresh = learntOut.read (learnt);
    if (const int now_ = state.getRawParameterValue (voice::paramInfo (voice::Param::RestoreOn).id)->load() >= 0.5f ? 1 : 0; now_ != restored)
    {
        restored = now_;
        engine.setProfile (hasProfile() ? &getProfile() : nullptr);
    }
    if (waitAfterRelearn > 0)
        --waitAfterRelearn;
    else if (! hasProfile() && fresh && learnt.restored == (restored == 1) && learntSeconds.load (std::memory_order_relaxed) >= kLearnSeconds)
    {
        profile[(std::size_t) restored] = learnt;
        profileKnown[(std::size_t) restored] = true;
        engine.setProfile (&getProfile());
    }
    if (capturing.load() && captured.load() >= capture.getNumSamples())
        stopCapture();
}

voices::LiveNatural::State ZygoteVoiceProcessor::getNaturalState() const
{
    if (naturalChosen && naturalProblem.isNotEmpty())
    {
        voices::LiveNatural::State s;
        s.what = voices::LiveNatural::State::Failed;
        s.problem = naturalProblem;
        return s;
    }
    return natural.getState();
}

void ZygoteVoiceProcessor::updateNatural()
{
    const auto p = readSettings();
    const auto quality = (voice::Quality) p.choice (voice::Param::Quality);
    const auto& a = chosen[(std::size_t) voice::VoiceEngine::TargetA];
    const auto theirs = quality == voice::Quality::Rvc && p.on (voice::Param::ConvertOn) ? getRvcVoice() : std::nullopt;
    const bool converts = p.on (voice::Param::ConvertOn) && a.id.isNotEmpty(), restores = p.on (voice::Param::RestoreOn);
    const bool chosenNow = quality == voice::Quality::Rvc ? theirs.has_value() : quality >= voice::Quality::NaturalFast && (converts || restores);
    if (std::exchange (rvcChosen, theirs.has_value()) != rvcChosen)
        naturalTick = 0; // another engine needs other networks
    auto& talk = natural.getTalk();
    using Key = large::NaturalMoments::Key;
    const auto pitch = (voice::PitchMode) p.choice (voice::Param::PitchMode);
    const auto material = (voice::Material) p.choice (voice::Param::Material);
    talk.key = pitch == voice::PitchMode::AsPerformed ? Key::Kept
               : pitch == voice::PitchMode::MatchOctave || material == voice::Material::Singing ? Key::Song
               : material == voice::Material::Speech ? Key::Speech : Key::Auto;
    talk.semitones = converts ? (float) p.get (voice::Param::Transpose) : 0.0f;
    talk.expression = converts ? (float) p.unit (voice::Param::Expression) : 1.0f;
    natural.setEnvelope ((float) p.unit (voice::Param::Envelope));
    {
        auto& t = natural.getRvcTalk();
        t.semitones = (float) p.get (voice::Param::RvcPitch);
        t.index = (float) p.unit (voice::Param::RvcIndex);
        t.envelope = (float) p.unit (voice::Param::RvcEnvelope);
        t.protect = (float) p.get (voice::Param::RvcProtect);
        t.speaker = juce::roundToInt (p.get (voice::Param::RvcSpeaker));
        t.autotune = p.on (voice::Param::RvcAutotune);
        t.strength = (float) p.unit (voice::Param::RvcAutotuneAmount);
        t.proposed = p.on (voice::Param::RvcProposed);
        t.wanted = (float) p.get (voice::Param::RvcProposedHz);
        t.formants = p.on (voice::Param::RvcFormant);
        t.quefrency = (float) p.get (voice::Param::RvcQuefrency);
        t.timbre = (float) p.get (voice::Param::RvcTimbre);
        t.silence = (float) p.get (voice::Param::RvcSilence);
        t.onlyVoice = p.on (voice::Param::RvcVad);
    }
    lightMute = theirs || (converts && sets[(std::size_t) voice::VoiceEngine::TargetA] == nullptr);
    if (chosenNow == naturalChosen && ! chosenNow)
        return;
    std::optional<voices::LiveNatural::Wish> wish;
    juce::String problem;
    if (theirs)
        wish = wishForRvc (p, *theirs, problem);
    else if (chosenNow)
    {
        voices::LiveNatural::Wish w;
        w.nets = large->setup();
        w.mends = ! converts;
        w.ruined = restores;
        w.size = large::NaturalMoments::kSizes[quality == voice::Quality::NaturalFast ? 0 : 1];
        w.allowance = large->allowanceOf (w.nets.card, w.size.chunk);
        const auto* own = converts || (p.on (voice::Param::SamePerson) && a.id.isNotEmpty()) ? library.find (a.id) : nullptr;
        if (own != nullptr)
            w.voice = own->file;
        // Whether the networks are there is asked once in a second: that goes to the disk.
        const bool look = naturalTick++ % 15 == 0 || ! naturalChosen;
        if (look ? ! large->canWorkLive (w.mends) : naturalProblem.isNotEmpty())
            problem = "The natural engine needs its networks: page FILE.";
        else if (converts && own == nullptr)
            problem = "This voice is not in the library of this computer.";
        else
            wish = std::move (w);
    }
    naturalChosen = chosenNow;
    naturalProblem = problem;
    if (wish && ! wish->rvc)
        if (const auto s = natural.getState(); s.what == voices::LiveNatural::State::Working && s.allowance > 0.0 && s.chunk == 0)
            // The latency stays while it plays. More than a quarter of a second of gaps, on a computer that is fast enough: from the next time on there is more room.
            if (const double needed = (double) s.missed > 0.25 * engine.sampleRate() && s.load < 0.97 ? voices::LiveNatural::roomier (s.allowance) : s.allowance; std::abs (needed - wish->allowance) > 1.0e-6)
                large->rememberAllowance (wish->nets.card, wish->size.chunk, needed);
    natural.want (std::move (wish));
}

/** What the live engine shall open for a voice of RVC, or what is missing for it. */
std::optional<voices::LiveNatural::Wish> ZygoteVoiceProcessor::wishForRvc (const voice::ParamSet& p, const networks::LargeStore::Voice& v, juce::String& problem)
{
    using State = voices::LiveNatural::State;
    const auto ear = (large::PitchEar) p.choice (voice::Param::RvcEar);
    const int embedder = p.choice (voice::Param::RvcEmbedder);
    const bool look = naturalTick++ % 15 == 0 || ! naturalChosen; // whether the networks are there is asked once in a second
    if (v.old)
        problem = v.about();
    else if (look ? ! large->lacking (v, embedder, ear, false).empty() : naturalProblem.isNotEmpty())
        problem = "This voice needs networks that are not installed: page RVC.";
    if (problem.isNotEmpty())
        return std::nullopt;
    voices::LiveNatural::Wish w;
    w.nets = large->setup();
    voices::LiveNatural::Wish::Rvc r;
    r.voice = large->forEngine (v, embedder);
    r.stamp = v.index().getLastModificationTime().toMilliseconds() + v.folder.getChildFile ("kind.txt").getLastModificationTime().toMilliseconds();
    r.ear = ear;
    const auto frames = [&p] (voice::Param q, double each) { return juce::roundToInt (p.get (q) / each); };
    const double ms = p.get (voice::Param::RvcChunk);
    r.size = { ms < 20.0 ? 0 : juce::jmax (2, juce::roundToInt (ms / 10.0)), frames (voice::Param::RvcCrossfade, 10.0), frames (voice::Param::RvcExtra, 0.01) };
    // What an earlier session has found out about this computer with such a voice.
    const auto key = juce::String (w.nets.card) + "_" + juce::String ((int) ear) + "_" + juce::String (large::RvcKind::nameOf (v.kind.make)) + "_" + juce::String (r.size.chunk) + (r.voice.index.empty() ? "" : "i");
    const auto known = large->paceOf (key);
    r.found = known.chunk;
    w.allowance = known.allowance;
    w.rvc = std::move (r);
    if (const auto s = natural.getState(); s.what == State::Working && s.chunk > 0 && rvcChosen)
    {
        // The latency stays while it plays. More than a twentieth of a second of gaps, on a computer that is fast enough: from the next time on there is more room.
        const networks::LargeStore::Pace now { s.chunk, (double) s.missed > 0.05 * engine.sampleRate() && s.load < 0.9 ? voices::LiveNatural::roomier (s.allowance, true) : s.allowance };
        if (now.chunk != known.chunk || std::abs (now.allowance - known.allowance) > 1.0e-6)
            large->rememberPace (key, now);
    }
    return w;
}

void ZygoteVoiceProcessor::chooseRvcVoice (const juce::String& id)
{
    rvcVoice = id;
    rvcName.clear();
    if (const auto v = getRvcVoice())
    {
        rvcName = v->name;
        large->setLastVoice (id);
    }
    updateHostDisplay (ChangeDetails {}.withNonParameterStateChanged (true));
}

void ZygoteVoiceProcessor::learnProfileAgain()
{
    natural.meetAgain();
    profileKnown = {}; // another singer: both
    engine.setProfile (nullptr);
    waitAfterRelearn = 2;
    // The engine keeps its own running estimate, which already follows the voice that is playing.
}

voice::ParamSet ZygoteVoiceProcessor::readSettings() const
{
    voice::ParamSet p;
    for (int i = 0; i < voice::kNumParams; ++i)
        p[(voice::Param) i] = state.getRawParameterValue (voice::paramInfo ((voice::Param) i).id)->load();
    return p;
}

presets::PresetManager& ZygoteVoiceProcessor::getPresetManager()
{
    JUCE_ASSERT_MESSAGE_THREAD
    if (presetManager == nullptr)
    {
        presetManager = std::make_unique<presets::PresetManager> (state);
        if (! nets->ready())
            presetManager->showOnly ([] (const juce::String& id) { return voices::LiveNatural::usesForFiles (voice::findParam (id.toStdString())); });
    }
    return *presetManager;
}

// ---- voices -----------------------------------------------------------------------------------------------

void ZygoteVoiceProcessor::chooseVoice (voice::VoiceEngine::Slot s, const juce::String& id)
{
    auto& c = chosen[(std::size_t) s];
    c = {};
    c.id = id;
    if (library.voices().empty())
        library.refresh();
    loadVoice (s);
    ++voiceGeneration;
    updateHostDisplay (ChangeDetails {}.withNonParameterStateChanged (true));
}

void ZygoteVoiceProcessor::loadVoice (voice::VoiceEngine::Slot s)
{
    auto& c = chosen[(std::size_t) s];
    auto& set = sets[(std::size_t) s];
    set = nullptr;
    c.problem.clear();
    if (c.id.isNotEmpty())
    {
        const auto* e = library.find (c.id);
        voices::VoiceFile v;
        if (e == nullptr)
            c.problem = "This voice is not in the library of this computer.";
        else if (const auto r = voices::VoiceFile::read (e->file, v); r.failed())
            c.problem = r.getErrorMessage();
        else
        {
            c.name = v.name;
            set = v.forEngine (nets->setups(), nets->revision());
            if (set == nullptr && ! nets->ready())
                ; // this build has no networks for the light engine: the natural one copies the voice from its recordings
            else if (set == nullptr)
            {
                const bool hasSound = std::any_of (v.recordings.begin(), v.recordings.end(), [] (const auto& k) { return k.flac.getSize() > 0; });
                c.problem = hasSound ? "Fitted to other networks: being fitted again." : "Fitted to other networks, and its recordings are not in the file.";
                if (hasSound && refitting != c.id)
                {
                    voices::VoiceMaker::Order o;
                    o.recordings = std::move (v.recordings);
                    v.recordings.clear();
                    o.voice = std::move (v);
                    o.target = e->file;
                    if (maker.start (std::move (o)))
                        refitting = c.id;
                }
            }
        }
    }
    engine.setVoice (s, set);
}

void ZygoteVoiceProcessor::startCapture()
{
    stopCapture();
    captureRate = getSampleRate();
    if (captureRate <= 0.0)
        return;
    capture.setSize (1, (int) (kCaptureSeconds * captureRate), false, true, true);
    captured.store (0);
    capturing.store (true, std::memory_order_release);
}

void ZygoteVoiceProcessor::stopCapture()
{
    if (! capturing.exchange (false))
        return;
    // The callback may still be writing its last block.
    const juce::ScopedLock guard (getCallbackLock());
}

juce::AudioBuffer<float> ZygoteVoiceProcessor::takeCapture (double& rate)
{
    stopCapture();
    rate = captureRate;
    juce::AudioBuffer<float> out (1, captured.load());
    out.copyFrom (0, 0, capture, 0, 0, out.getNumSamples());
    capture.setSize (1, 0);
    captured.store (0);
    return out;
}

// ---- state ------------------------------------------------------------------------------------------------

void ZygoteVoiceProcessor::getStateInformation (juce::MemoryBlock& destData)
{
    auto tree = state.copyState();
    tree.setProperty ("stateVersion", params::kStateVersion, nullptr);
    for (const auto& type : { juce::Identifier (EditHistory::kCompareType), kVoicesType, kProfileType, kProfileType, kPerformerType, juce::Identifier (voices::SpokenText::kType) })
        tree.removeChild (tree.getChildWithName (type), nullptr);
    if (spoken.text.isNotEmpty())
        tree.appendChild (spoken.save(), nullptr);
    tree.appendChild (history.saveCompareState(), nullptr);
    juce::ValueTree v (kVoicesType);
    for (std::size_t s = 0; s < chosen.size(); ++s)
        if (chosen[s].id.isNotEmpty())
        {
            v.setProperty (kSlotNames[s], chosen[s].id, nullptr);
            v.setProperty (juce::String (kSlotNames[s]) + "Name", chosen[s].name, nullptr);
        }
    if (rvcVoice.isNotEmpty())
    {
        v.setProperty ("rvc", rvcVoice, nullptr);
        v.setProperty ("rvcName", rvcName, nullptr);
    }
    tree.appendChild (v, nullptr);
    for (std::size_t k = 0; k < profile.size(); ++k)
    {
        if (! profileKnown[k])
            continue;
        juce::ValueTree p (kProfileType);
        const auto& n = profile[k].normal;
        p.setProperty ("top", n.top, nullptr);
        p.setProperty ("mu", n.mu, nullptr);
        p.setProperty ("sd", n.sd, nullptr);
        p.setProperty ("clear", n.clear, nullptr);
        p.setProperty ("clearSpread", n.clearSpread, nullptr);
        p.setProperty ("tilt", n.tilt, nullptr);
        p.setProperty ("tiltSpread", n.tiltSpread, nullptr);
        p.setProperty ("singing", profile[k].singing, nullptr);
        p.setProperty ("restored", k == 1, nullptr);
        if (const auto& heard = profile[k].colour; heard.known())
        {
            juce::StringArray numbers;
            for (std::size_t kind = 0; kind < heard.mean.size(); ++kind)
            {
                numbers.add (juce::String (heard.weight[kind], 1));
                for (const float shade : heard.mean[kind])
                    numbers.add (juce::String (shade, 2));
            }
            p.setProperty ("colour", numbers.joinIntoString (" "), nullptr);
        }
        tree.appendChild (p, nullptr);
    }
    if (const auto& talk = natural.getTalk(); talk.his[0].load() > 0.0f)
    {
        juce::StringArray numbers;
        for (const auto& hz : talk.his)
            numbers.add (juce::String (hz.load(), 2));
        juce::ValueTree p (kPerformerType);
        p.setProperty ("pitch", numbers.joinIntoString (" "), nullptr);
        p.setProperty ("sings", talk.sings.load(), nullptr);
        tree.appendChild (p, nullptr);
    }
    if (auto xml = tree.createXml())
        copyXmlToBinary (*xml, destData);
}

void ZygoteVoiceProcessor::setStateInformation (const void* data, int sizeInBytes)
{
    auto xml = getXmlFromBinary (data, sizeInBytes);
    if (xml == nullptr || ! xml->hasTagName (state.state.getType()))
        return;
    auto tree = juce::ValueTree::fromXml (*xml);
    const auto compare = tree.getChildWithName (EditHistory::kCompareType), v = tree.getChildWithName (kVoicesType), said = tree.getChildWithName (voices::SpokenText::kType), performer = tree.getChildWithName (kPerformerType);
    std::vector<juce::ValueTree> saved;
    for (const auto& child : tree)
        if (child.hasType (kProfileType))
            saved.push_back (child);
    for (const auto& child : { compare, v, said, performer })
        tree.removeChild (child, nullptr);
    spoken = voices::SpokenText::load (said);
    for (const auto& child : saved)
        tree.removeChild (child, nullptr);
    juce::StringArray present;
    for (const auto& child : tree)
        present.add (child.getProperty ("id").toString());
    state.replaceState (tree);
    // Parameters that a session does not contain (saved by an older version) take their defaults.
    for (auto* prm : getParameters())
        if (auto* ranged = dynamic_cast<juce::RangedAudioParameter*> (prm))
            if (! present.contains (ranged->getParameterID()))
                ranged->setValueNotifyingHost (ranged->getDefaultValue());
    history.restoreCompareState (compare);

    profileKnown = {};
    for (const auto& p : saved)
    {
        voice::VoiceNormal n;
        const auto read = [&p] (const char* name, double low, double high, double& to) {
            const double x = p.getProperty (name, to);
            if (std::isfinite (x))
                to = juce::jlimit (low, high, x);
        };
        read ("top", -110.0, 20.0, n.top);
        read ("mu", 5.0, 11.0, n.mu);
        read ("sd", 0.02, 2.0, n.sd);
        read ("clear", -60.0, 90.0, n.clear);
        read ("clearSpread", 0.5, 40.0, n.clearSpread);
        read ("tilt", -60.0, 90.0, n.tilt);
        read ("tiltSpread", 0.5, 40.0, n.tiltSpread);
        const bool mended = p.getProperty ("restored", false);
        voice::HeardColour heard;
        if (const auto numbers = juce::StringArray::fromTokens (p.getProperty ("colour").toString(), " ", {}); mended && numbers.size() == 2 * (voice::kBands + 1))
            for (std::size_t kind = 0; kind < heard.mean.size(); ++kind)
            {
                const auto number = [&] (int i) { const float x = numbers[(int) kind * (voice::kBands + 1) + i].getFloatValue(); return std::isfinite (x) ? x : 0.0f; };
                heard.weight[kind] = juce::jlimit (0.0f, 1.0e6f, number (0));
                for (int b = 0; b < voice::kBands; ++b)
                    heard.mean[kind][(std::size_t) b] = juce::jlimit (-120.0f, 40.0f, number (b + 1));
            }
        profile[mended ? 1 : 0] = { n, (bool) p.getProperty ("singing", false), mended, heard };
        profileKnown[mended ? 1 : 0] = true;
    }
    restored = readSettings().on (voice::Param::RestoreOn) ? 1 : 0;
    engine.setProfile (hasProfile() ? &getProfile() : nullptr);
    {
        auto& talk = natural.getTalk();
        const auto numbers = juce::StringArray::fromTokens (performer.getProperty ("pitch").toString(), " ", {});
        bool good = numbers.size() == (int) talk.his.size();
        for (const auto& s : numbers)
            good = good && s.getFloatValue() > 20.0f && s.getFloatValue() < 2000.0f;
        talk.sings = good && (bool) performer.getProperty ("sings", false);
        for (std::size_t i = talk.his.size(); i-- > 0;)
            talk.his[i] = good ? numbers[(int) i].getFloatValue() : 0.0f;
    }

    library.refresh();
    for (std::size_t s = 0; s < chosen.size(); ++s)
    {
        chosen[s] = {};
        chosen[s].id = v.getProperty (kSlotNames[s]).toString();
        chosen[s].name = v.getProperty (juce::String (kSlotNames[s]) + "Name").toString();
        loadVoice ((voice::VoiceEngine::Slot) s);
    }
    if (const auto theirs = v.getProperty ("rvc").toString(); theirs.isNotEmpty()) // a session of version 0.1 has none, and goes on with the last one
    {
        rvcVoice = theirs;
        rvcName = v.getProperty ("rvcName").toString();
    }
    ++voiceGeneration;
    updateNatural();
}

juce::AudioProcessorEditor* ZygoteVoiceProcessor::createEditor() { return new ZygoteVoiceEditor (*this); }
} // namespace zygote

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new zygote::ZygoteVoiceProcessor(); }
