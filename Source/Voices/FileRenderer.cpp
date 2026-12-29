#include "Voices/FileRenderer.h"

#include "Large/LargeEngine.h"
#include "Large/Natural.h"
#include "Voices/NaturalVoices.h"

namespace zygote::voices
{
namespace
{
/** Faithful / Clean, for a recording that is said anew by its own voice: how ruined, in dB from the good one, a place may be and still be half believed. 10 at Faithful, 2.5 in the middle, 0.6 at Clean. */
double trustOf (const voice::ParamSet& p) { return p.on (voice::Param::RestoreOn) ? 2.5 * std::pow (4.0, 1.0 - 2.0 * p.unit (voice::Param::Restore)) : 2.5; }

/** The text of a recording: as it is known, or written down now, or with the words that the user has changed looked for in the sound. Without a scribe it stays what it was. x: 16 kHz. */
juce::Result textOf (large::LargeNets& nets, const std::vector<float>& x, const FileRenderer::Order& o, SpokenText& text, const large::Progress& progress)
{
    text = o.text.known;
    text.problem.clear();
    if (! text.isOf (o.input))
        text.follow (o.input);
    std::string error;
    large::Script now;
    const bool nobody = text.text.trim().isEmpty() && text.script.words.empty();
    if (! o.text.scribe || (! nobody && ! text.isAhead()))
        return juce::Result::ok();
    if (nobody ? ! large::scribe::write (nets, x, o.text.language.toStdString(), now, progress, error)
               : ! large::scribe::correct (nets, x, text.script, text.text.toStdString(), text.right, now, progress, error))
        return juce::Result::fail (error);
    text.script = std::move (now);
    text.text = juce::String::fromUTF8 (text.script.text().c_str());
    return juce::Result::ok();
}
} // namespace

FileRenderer::FileRenderer() : Thread ("ZYGOTE VOICE file renderer") {}

FileRenderer::~FileRenderer()
{
    cancelPendingUpdate();
    stopThread (20000);
}

bool FileRenderer::start (Order order)
{
    if (isThreadRunning())
        return false;
    job = std::move (order);
    progress = 0.0;
    startThread (juce::Thread::Priority::low);
    return true;
}

void FileRenderer::run()
{
    const auto began = juce::Time::getMillisecondCounterHiRes();
    auto said = std::make_shared<SpokenText>();
    result = render (job, [this] (double p) {
        progress = p;
        return ! threadShouldExit();
    }, said.get());
    spoken = said->script.words.empty() && ! said->isOf (job.input) ? nullptr : std::move (said); // also when the rest has failed: the words are known now
    if (job.text.only)
        return triggerAsyncUpdate();
    juce::AudioFormatManager formats;
    formats.registerBasicFormats();
    if (result.wasOk())
        if (const std::unique_ptr<juce::AudioFormatReader> in (formats.createReaderFor (job.input)); in != nullptr && in->lengthInSamples > 0)
            cost = 0.001 * (juce::Time::getMillisecondCounterHiRes() - began) * in->sampleRate / (double) in->lengthInSamples;
    triggerAsyncUpdate();
}

void FileRenderer::handleAsyncUpdate()
{
    stopThread (20000);
    const auto r = result;
    const auto f = job.text.only ? juce::File() : job.output;
    job = {};
    if (onFinished)
        onFinished (r, f);
}

std::shared_ptr<const SpokenText> FileRenderer::takeText() { return isThreadRunning() ? nullptr : std::exchange (spoken, nullptr); }

std::unordered_map<juce::String, juce::String> FileRenderer::provenance (const Order& o)
{
    auto* d = new juce::DynamicObject();
    const bool changed = o.rvc != nullptr || o.natural != juce::File() || (o.voices[0] != nullptr && o.parameters.on (voice::Param::ConvertOn));
    d->setProperty ("synthetic", changed);
    d->setProperty ("digitalSourceType", "http://cv.iptc.org/newscodes/digitalsourcetype/compositeWithTrainedAlgorithmicMedia");
    d->setProperty ("tool", juce::String ("ZYGOTE VOICE ") + ZYGOTE_VERSION_STRING);
    d->setProperty ("process", changed ? "voice conversion of a human performance" : "restoration of a voice recording");
    if (changed)
    {
        d->setProperty ("voice", o.voiceName);
        d->setProperty ("voiceId", o.voiceId);
    }
    d->setProperty ("date", juce::Time::getCurrentTime().toISO8601 (true));
    const auto statement = juce::JSON::toString (juce::var (d), true);
    return { { juce::WavAudioFormat::riffInfoComment, (changed ? "AI-converted voice. " : "Voice recording restored with AI. ") + statement },
             { juce::WavAudioFormat::riffInfoSoftware, juce::String ("ZYGOTE VOICE ") + ZYGOTE_VERSION_STRING },
             { juce::WavAudioFormat::riffInfoKeywords, changed ? "AI-generated; synthetic voice; voice conversion" : "AI-processed; voice restoration" } };
}

juce::Result FileRenderer::render (const Order& o, const std::function<bool (double)>& keepGoing, SpokenText* said)
{
    SpokenText unread;
    auto& text = said != nullptr ? *said : unread;
    juce::AudioFormatManager formats;
    formats.registerBasicFormats();
    const std::unique_ptr<juce::AudioFormatReader> in (formats.createReaderFor (o.input));
    if (in == nullptr || in->lengthInSamples <= 0 || in->sampleRate < 7900.0 || in->sampleRate > 200000.0)
        return juce::Result::fail (o.input.getFileName() + " is no sound file that can be used (8 to 192 kHz).");
    if (o.text.only)
    {
        if ((double) in->lengthInSamples / in->sampleRate > kLongest)
            return juce::Result::fail ("The words are written down for files of up to 20 minutes. Cut " + o.input.getFileName() + " into parts.");
        juce::AudioBuffer<float> whole ((int) std::min (in->numChannels, 2u), (int) in->lengthInSamples);
        in->read (&whole, 0, whole.getNumSamples(), 0, true, whole.getNumChannels() > 1);
        std::vector<float> x (whole.getReadPointer (0), whole.getReadPointer (0) + whole.getNumSamples());
        for (std::size_t i = 0; whole.getNumChannels() > 1 && i < x.size(); ++i)
            x[i] = 0.5f * (x[i] + whole.getSample (1, (int) i));
        large::LargeNets nets (o.nets);
        return textOf (nets, large::resample (x, in->sampleRate, 16000.0), o, text, keepGoing);
    }
    const bool changing = o.setups[(std::size_t) voice::Quality::High].ready() && o.voices[0] != nullptr && o.parameters.on (voice::Param::ConvertOn);
    const bool anew = o.rvc != nullptr || o.natural != juce::File() || o.himself; // one voice that is not the light engine's says it all
    if (! changing && ! anew && ! o.parameters.on (voice::Param::RestoreOn))
        return juce::Result::fail ("There is no voice to convert to, and the restoration is off.");

    const int channels = (int) std::min (in->numChannels, 2u);
    constexpr int kBlock = 1024;
    const double rate = large::workingRate (in->sampleRate), seconds = (double) in->lengthInSamples / in->sampleRate;
    if ((o.large || anew) && seconds > kLongest)
        return juce::Result::fail ("This engine takes files of up to 20 minutes. Cut " + o.input.getFileName() + " into parts, or use the light engine.");
    juce::AudioBuffer<float> raised; // a recording with a low sampling rate as a whole, at a higher one
    if (rate != in->sampleRate)
    {
        if (seconds > kLongest)
            return juce::Result::fail ("Files with a sampling rate below 32 kHz may last up to 20 minutes. Cut " + o.input.getFileName() + " into parts.");
        juce::AudioBuffer<float> whole (channels, (int) in->lengthInSamples);
        in->read (&whole, 0, whole.getNumSamples(), 0, true, channels > 1);
        for (int c = 0; c < channels; ++c)
        {
            const auto y = large::resample (std::vector<float> (whole.getReadPointer (c), whole.getReadPointer (c) + whole.getNumSamples()), in->sampleRate, rate);
            if (c == 0)
                raised.setSize (channels, (int) y.size());
            raised.copyFrom (c, 0, y.data(), raised.getNumSamples());
        }
    }
    auto p = o.parameters;
    p.set (voice::Param::Quality, (double) voice::Quality::High);
    p.set (voice::Param::Bypass, 0.0);
    p.set (voice::Param::Monitor, 0.0);
    if (anew)
    {
        p.set (voice::Param::ConvertOn, 0.0);
        p.set (voice::Param::LayerOn, 0.0);
    }
    const auto engine = std::make_unique<voice::VoiceEngine>();
    engine->setParameters (p);
    engine->prepare (rate, kBlock, o.setups);
    for (int s = 0; s < voice::VoiceEngine::kSlots; ++s)
        engine->setVoice ((voice::VoiceEngine::Slot) s, o.voices[(std::size_t) s]);

    juce::AudioBuffer<float> b (2, kBlock);
    const juce::int64 total = raised.getNumSamples() > 0 ? raised.getNumSamples() : in->lengthInSamples;
    const auto read = [&] (juce::int64 at) {
        b.clear();
        const int n = (int) std::min<juce::int64> (kBlock, total - at);
        if (n > 0 && raised.getNumSamples() > 0)
            for (int c = 0; c < channels; ++c)
                b.copyFrom (c, 0, raised, c, (int) at, n);
        else if (n > 0)
            in->read (&b, 0, n, at, true, channels > 1);
    };
    // One walk through the file, in time with it. sink: the next samples; null for a walk that only looks.
    const auto walk = [&] (juce::int64 length, const std::function<bool (const juce::AudioBuffer<float>&, int)>& sink, double from, double to) {
        engine->reset();
        const juce::int64 late = engine->latency();
        juce::int64 written = 0;
        for (juce::int64 at = 0; written < length; at += kBlock)
        {
            read (at);
            float* io[2] { b.getWritePointer (0), channels > 1 ? b.getWritePointer (1) : nullptr };
            engine->process (io, channels, kBlock);
            const int skip = (int) juce::jlimit<juce::int64> (0, kBlock, late - at);
            const int n = (int) std::min<juce::int64> (kBlock - skip, length - written);
            if (n > 0)
            {
                const juce::AudioBuffer<float> part (b.getArrayOfWritePointers(), channels, skip, n);
                if (sink && ! sink (part, n))
                    return juce::Result::fail ("The disk is full or the file is locked.");
                written += n;
            }
            if (at % (kBlock * 64) == 0 && ! keepGoing (from + (to - from) * (double) written / (double) length))
                return juce::Result::fail ("Stopped.");
        }
        return juce::Result::ok();
    };
    // First of all: what is normal for this voice. The conversion then knows it from the first sample on.
    const auto silent = juce::Result::fail ("There is hardly any voice in " + o.input.getFileName() + ".");
    const auto known = std::min (total, (juce::int64) (180.0 * rate));
    const auto samples = [&] (juce::int64 count) {
        std::vector<float> x;
        x.reserve ((std::size_t) count);
        for (juce::int64 at = 0; at < count; at += kBlock)
        {
            read (at);
            for (int i = 0; i < std::min<juce::int64> (kBlock, count - at); ++i)
                x.push_back (channels > 1 ? 0.5f * (b.getSample (0, i) + b.getSample (1, i)) : b.getSample (0, i));
        }
        return x;
    };
    const bool restoring = p.on (voice::Param::RestoreOn);
    voice::KnownSource normal;
    if (o.profile != nullptr && o.profile->restored == restoring)
        normal = *o.profile;
    else if (restoring) // the restored voice is the one that counts, and only the engine knows it
    {
        if (const auto r = walk (known, nullptr, 0.0, 0.05); r.failed())
            return r;
        const auto& f = engine->telemetry().frame;
        if (f.learnt < 0.5)
            return silent;
        normal = { f.normal, ! f.heardSpeech, true, f.colour };
    }
    else
    {
        const auto x = samples (known);
        voice::Track t;
        voice::analyseRecording (x.data(), (int) x.size(), rate, {}, t);
        if (! voice::knowSource (t, normal))
            return silent;
    }
    engine->setProfile (&normal);
    if (! keepGoing (0.05))
        return juce::Result::fail ("Stopped.");

    std::array<std::vector<float>, (std::size_t) voice::Pipeline::kLanes> fresh;
    if (anew)
    {
        large::LargeNets nets (o.nets);
        std::string error;
        auto x = samples (total);
        if (restoring && o.rvc != nullptr) // the natural engine has learnt to hear bad recordings
        {
            std::array<std::vector<float>, (std::size_t) voice::Pipeline::kLanes> heard;
            engine->offline.heard = &heard;
            if (const auto r = walk (total, nullptr, 0.05, 0.15); r.failed())
                return r;
            engine->offline = {};
            x = std::move (heard[0]);
            x.resize ((std::size_t) total, 0.0f);
        }
        const auto part = [&keepGoing] (double from, double to) { return [&keepGoing, from, to] (double q) { return keepGoing (from + (to - from) * q); }; };
        std::vector<float> y;
        double made = 44100.0;
        if (o.rvc != nullptr)
        {
            std::unique_ptr<const large::RvcIndex> index;
            if (! o.rvc->index.empty() && (index = large::RvcIndex::read (o.rvc->index, error)) == nullptr)
                return juce::Result::fail (error);
            const large::RvcSettings how { p.get (voice::Param::Transpose), p.unit (voice::Param::Accent) };
            if (! large::convertWithRvc (nets, o.rvc->folder, o.rvc->kind, index.get(), large::resample (x, rate, 16000.0), how, y, part (0.15, 0.90), error))
                return juce::Result::fail (error);
            made = o.rvc->kind.rate;
        }
        else
        {
            std::vector<float> reference;
            // What is said in it: the restoration hears better with the text in its hand.
            // If the scribe cannot work here (a card with too little memory) it does without, and says so.
            if (restoring || o.himself)
                if (const auto r = textOf (nets, large::resample (x, rate, 16000.0), o, text, part (0.05, 0.10)); r.failed())
                {
                    if (! keepGoing (0.05))
                        return juce::Result::fail ("Stopped.");
                    text.problem = r.getErrorMessage();
                }
            const auto* const script = text.script.words.empty() ? nullptr : &text.script;
            // A bad recording of the performer is mended first, by the network that has learnt nothing else; then it changes its voice.
            if (restoring && ! o.himself && nets.has ("restorer"))
            {
                auto bad = large::resample (x, rate, 44100.0);
                large::NaturalVoice own;
                large::NaturalSettings how;
                how.himself = true;
                how.key = large::NaturalSettings::Key::Kept;
                how.tone = 0.0;
                how.likeness = 0.0;
                how.shut = 1.0;
                how.trust = trustOf (o.parameters);
                how.script = script;
                std::vector<float> good;
                if (! large::NaturalVoice::make (nets, bad, own, part (0.10, 0.13), error, true, script) || ! large::convertNaturally (nets, own, bad, how, good, part (0.13, 0.15), error))
                    return juce::Result::fail (error);
                x = large::resample (good, 44100.0, rate);
                x.resize ((std::size_t) total, 0.0f);
            }
            if (o.himself)
                reference = large::resample (x, rate, 44100.0);
            large::NaturalVoice voice;
            if (o.himself)
            {
                if (! large::NaturalVoice::make (nets, std::move (reference), voice, part (0.15, 0.25), error, true, script))
                    return juce::Result::fail (error);
            }
            else if (const auto r = naturalVoiceOf (nets, o.natural, voice, part (0.15, 0.25)); r.failed())
                return r;
            using Key = large::NaturalSettings::Key;
            const auto pitch = (voice::PitchMode) p.choice (voice::Param::PitchMode);
            const auto material = (voice::Material) p.choice (voice::Param::Material);
            large::NaturalSettings how;
            how.key = pitch == voice::PitchMode::AsPerformed ? Key::Kept
                      : pitch == voice::PitchMode::MatchOctave || material == voice::Material::Singing ? Key::Song
                      : material == voice::Material::Speech ? Key::Speech : Key::Auto;
            how.semitones = p.get (voice::Param::Transpose);
            how.likeness = p.unit (voice::Param::Similarity);
            how.dynamics = p.unit (voice::Param::Expression);
            how.height = p.unit (voice::Param::Emotion);
            how.breath = std::max (0.0, (p.unit (voice::Param::Breath) - 0.3) / 0.7); // nothing at its usual 30 %: without it the voice was liked better (docs/validation/results.md, 36)
            if (o.himself) // the same voice in the same key, but not in the colour of a telephone
            {
                how.himself = true;
                how.key = Key::Kept;
                how.tone = 0.0;
                how.likeness = 0.0;
                how.shut = 1.0;
                how.trust = trustOf (o.parameters);
                how.script = script;
            }
            if (! large::convertNaturally (nets, voice, large::resample (x, rate, 44100.0), how, y, part (0.25, 0.90), error))
                return juce::Result::fail (error);
        }
        fresh[0] = large::resample (y, made, rate);
        fresh[0].resize ((std::size_t) total, 0.0f);
        engine->offline.sound[0] = &fresh[0];
    }
    else if (o.large)
    {
        large::LargeNets nets (o.nets);
        const auto part = [&] (double from, double to) { return [&keepGoing, from, to] (double p) { return keepGoing (from + (to - from) * p); }; };
        std::string error;
        std::vector<voice::PitchHint> hints;
        std::array<std::vector<voice::TargetFrame>, (std::size_t) voice::Pipeline::kLanes> targets;
        std::array<std::vector<std::array<float, (std::size_t) voice::kSurface>>, (std::size_t) voice::Pipeline::kLanes> surfaces;
        std::array<std::vector<float>, (std::size_t) voice::Pipeline::kLanes> heard;
        if (nets.has ("rmvpe") && ! nets.pitch (large::resample (samples (total), rate, 16000.0), hints, part (0.05, 0.10), error))
            return juce::Result::fail (error);
        engine->offline.hints = hints.empty() ? nullptr : &hints;
        engine->offline.targets = &targets;
        engine->offline.surfaces = &surfaces;
        engine->offline.heard = &heard;
        if (const auto r = walk (total, nullptr, 0.10, 0.25); r.failed())
            return r;
        engine->offline = {};
        const std::size_t lanes = p.on (voice::Param::LayerOn) ? 2 : 1;
        for (std::size_t l = 0; l < lanes; ++l)
        {
            const double width = 0.65 / (double) lanes, from = 0.25 + width * (double) l;
            if (! large::renew (nets, { &targets[l], &heard[l], &surfaces[l] }, p.unit (voice::Param::Texture), rate, (std::size_t) total, fresh[l], part (from, from + width), error))
                return juce::Result::fail (error);
            engine->offline.sound[l] = &fresh[l];
        }
    }

    juce::TemporaryFile temporary (o.output);
    {
        std::unique_ptr<juce::OutputStream> stream = std::make_unique<juce::FileOutputStream> (temporary.getFile());
        if (! static_cast<juce::FileOutputStream&> (*stream).openedOk())
            return juce::Result::fail ("The result cannot be written to " + o.output.getFullPathName());
        juce::WavAudioFormat wav;
        const auto writer = wav.createWriterFor (stream, juce::AudioFormatWriterOptions {}
                                                             .withSampleRate (rate)
                                                             .withNumChannels (channels)
                                                             .withBitsPerSample (24)
                                                             .withMetadataValues (provenance (o)));
        if (writer == nullptr)
            return juce::Result::fail ("The result cannot be written to " + o.output.getFullPathName());
        if (const auto r = walk (total, [&] (const juce::AudioBuffer<float>& part, int n) { return writer->writeFromAudioSampleBuffer (part, 0, n); }, o.large || anew ? 0.90 : 0.05, 1.0); r.failed())
            return r;
    }
    return temporary.overwriteTargetFileWithTemporary() ? juce::Result::ok() : juce::Result::fail ("The result cannot be written to " + o.output.getFullPathName());
}
} // namespace zygote::voices
