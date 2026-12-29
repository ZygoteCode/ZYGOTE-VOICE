#include "Voices/VoiceMaker.h"

#include "DSP/Engine/SourceProfile.h"
#include "Large/Signal.h"
#include "Large/Surface.h"

namespace zygote::voices
{
namespace
{
constexpr double kLongest = 3600.0; // seconds of one voice

struct Audio
{
    std::vector<float> x;
    double rate = 0.0;
};

juce::Result decode (juce::AudioFormatReader& r, Audio& out)
{
    if (r.sampleRate < 7900.0 || r.sampleRate > 200000.0 || r.lengthInSamples <= 0 || r.numChannels < 1)
        return juce::Result::fail ("has a format that cannot be used");
    const auto length = (int) std::min<juce::int64> (r.lengthInSamples, (juce::int64) (kLongest * r.sampleRate));
    juce::AudioBuffer<float> b ((int) std::min (r.numChannels, 2u), length);
    if (! r.read (&b, 0, length, 0, true, b.getNumChannels() > 1))
        return juce::Result::fail ("could not be read");
    out.rate = r.sampleRate;
    out.x.assign (b.getReadPointer (0), b.getReadPointer (0) + length);
    if (b.getNumChannels() > 1)
        for (int i = 0; i < length; ++i)
            out.x[(std::size_t) i] = 0.5f * (out.x[(std::size_t) i] + b.getSample (1, i));
    if (const double rate = large::workingRate (out.rate); rate != out.rate)
    {
        out.x = large::resample (out.x, out.rate, rate);
        out.rate = rate;
    }
    return juce::Result::ok();
}

juce::MemoryBlock encode (const Audio& a)
{
    juce::MemoryBlock block;
    juce::FlacAudioFormat flac;
    std::unique_ptr<juce::OutputStream> s = std::make_unique<juce::MemoryOutputStream> (block, false);
    if (auto w = flac.createWriterFor (s, juce::AudioFormatWriterOptions {}.withSampleRate (a.rate).withNumChannels (1).withBitsPerSample (24)))
    {
        const float* c[] { a.x.data() };
        w->writeFromFloatArrays (c, 1, (int) a.x.size());
    }
    return block;
}

double quantile (std::vector<float> v, double q)
{
    if (v.empty())
        return 0.0;
    const auto k = (std::ptrdiff_t) (q * (double) (v.size() - 1));
    std::nth_element (v.begin(), v.begin() + k, v.end());
    return v[(std::size_t) k];
}

Report examine (const std::vector<Audio>& audio, const std::vector<voice::ReferenceTake>& takes, const voice::VoiceModel& m)
{
    Report r;
    r.seconds = m.seconds;
    r.voicedSeconds = m.voicedSeconds;
    r.lowestHz = m.lowestHz;
    r.highestHz = m.highestHz;
    r.medianHz = std::exp2 (m.normal.mu);
    std::vector<float> loud;
    voice::MaterialObserver material;
    double held = 0.0, frames = 0.0;
    const double span = std::max (0.01, std::log2 (std::max (m.highestHz, 1.0) / std::max (m.lowestHz, 1.0)));
    for (const auto& t : takes)
        for (int i = 0; i < t.track.frames(); ++i)
        {
            const auto k = (std::size_t) i;
            loud.push_back (t.track.loudness[k]);
            material.add (t.track.f0[k]);
            if (t.track.f0[k] > 0.0f && t.track.loudness[k] > m.normal.top - 35.0)
            {
                frames += 1.0;
                held += material.heldShare();
                const double p = std::log2 (t.track.f0[k] / m.lowestHz) / span;
                r.registers[(std::size_t) std::clamp ((int) (3.0 * p), 0, 2)] += 1.0;
            }
        }
    std::array<double, (std::size_t) voice::kEnvelope> sum {};
    for (const auto& t : takes)
        for (int i = 0; i < t.track.frames(); ++i)
        {
            const auto k = (std::size_t) i;
            if (t.track.f0[k] > 0.0f && t.track.loudness[k] > m.normal.top - 25.0)
                for (std::size_t b = 0; b < (std::size_t) voice::kBands; ++b)
                {
                    sum[b] += (t.track.envelope[k].harmonic[b] - t.track.loudness[k]) / std::max (frames, 1.0);
                    sum[b + (std::size_t) voice::kBands] += (t.track.envelope[k].noise[b] - t.track.loudness[k]) / std::max (frames, 1.0);
                }
        }
    for (std::size_t b = 0; b < sum.size(); ++b)
        r.colour[b] = (float) sum[b];
    for (auto& v : r.registers)
        v /= std::max (frames, 1.0);
    r.held = held / std::max (frames, 1.0);
    r.noiseDb = quantile (loud, 0.95) - quantile (loud, 0.03);
    int last = 0;
    for (int b = 0; b < voice::kBands; ++b)
        if (m.seen[(std::size_t) b] > 0.0f)
            last = b;
    r.bandwidthHz = last == voice::kBands - 1 ? 20000.0 : voice::bandAxis().centre[(std::size_t) last];
    double full = 0.0, count = 0.0;
    for (const auto& a : audio)
    {
        for (std::size_t i = 1; i < a.x.size(); ++i)
            full += std::abs (a.x[i]) > 0.985f && std::abs (a.x[i] - a.x[i - 1]) < 1.0e-4f ? 1.0 : 0.0;
        count += (double) a.x.size();
    }
    r.clipped = full / std::max (count, 1.0);

    // What would help most, in the order in which it helps.
    if (r.seconds < 10.0)
        r.advice.add ("Only " + juce::String (r.seconds, 1) + " s of voice: ten seconds or more give a clearly closer voice.");
    else if (r.seconds < 60.0)
        r.advice.add ("One to three minutes would tell more about rare sounds.");
    if (r.noiseDb < 35.0)
        r.advice.add ("The background is only " + juce::String (juce::roundToInt (r.noiseDb)) + " dB under the voice. A cleaner recording helps.");
    if (r.clipped > 1.0e-5)
        r.advice.add ("Some passages are overloaded.");
    if (r.bandwidthHz < 11000.0)
        r.advice.add ("Nothing above " + juce::String (r.bandwidthHz / 1000.0, 1) + " kHz: the treble is filled in from what is usual for similar voices.");
    if (span < 0.5)
        r.advice.add ("The pitch hardly moves. Higher and lower passages would tell how the voice changes with its register.");
    if (r.advice.isEmpty())
        r.advice.add ("Good material.");
    return r;
}
} // namespace

namespace
{
/** What a voice shows without any network: enough for the report, not for the light engine. */
voice::VoiceModel factsOf (const std::vector<voice::ReferenceTake>& takes, const voice::VoiceNormal& normal)
{
    voice::VoiceModel m;
    m.normal = normal;
    voice::bandsSeen (takes, m.seen);
    std::vector<double> pitches;
    for (const auto& t : takes)
        for (std::size_t k = 0; k < (std::size_t) t.track.frames(); ++k)
            if (t.track.loudness[k] > normal.top - 35.0)
            {
                m.seconds += voice::kFrameSeconds;
                if (t.track.f0[k] > 0.0f)
                {
                    m.voicedSeconds += voice::kFrameSeconds;
                    pitches.push_back (t.track.f0[k]);
                }
            }
    std::sort (pitches.begin(), pitches.end());
    if (! pitches.empty())
    {
        m.lowestHz = pitches[pitches.size() * 3 / 100];
        m.highestHz = pitches[pitches.size() - 1 - pitches.size() * 3 / 100];
    }
    return m;
}
} // namespace

VoiceMaker::VoiceMaker() : Thread ("ZYGOTE VOICE voice maker") {}

VoiceMaker::~VoiceMaker()
{
    cancelPendingUpdate();
    stopThread (20000);
}

bool VoiceMaker::start (Order order)
{
    if (isThreadRunning() || ! order.voice.consent.valid())
        return false;
    job = std::move (order);
    progress = 0.0;
    startThread (juce::Thread::Priority::low);
    return true;
}

juce::String VoiceMaker::getStage() const
{
    const juce::ScopedLock guard (stageLock);
    return stage;
}

void VoiceMaker::run()
{
    result = make (job, *nets, [this] (double p, const juce::String& s) {
        progress = p;
        const juce::ScopedLock guard (stageLock);
        stage = s;
        return ! threadShouldExit();
    });
    triggerAsyncUpdate();
}

void VoiceMaker::handleAsyncUpdate()
{
    stopThread (20000);
    const auto r = result;
    const auto f = job.target;
    job = {};
    if (onFinished)
        onFinished (r, f);
}

juce::Result VoiceMaker::make (Order& o, const networks::NetworkStore& nets, const std::function<bool (double, const juce::String&)>& keepGoing)
{
    if (! o.voice.consent.valid())
        return juce::Result::fail ("Please confirm that you may use this voice.");
    juce::AudioFormatManager formats;
    formats.registerBasicFormats();

    // 1. The recordings.
    std::vector<Audio> audio;
    std::vector<Recording> kept;
    const auto total = o.files.size() + o.recordings.size() + (o.captured.getNumSamples() > 0 ? 1u : 0u);
    double seconds = 0.0;
    const auto take = [&] (juce::AudioFormatReader* r, const juce::String& name) -> juce::Result {
        const std::unique_ptr<juce::AudioFormatReader> reader (r);
        Audio a;
        const auto ok = reader != nullptr ? decode (*reader, a) : juce::Result::fail ("is no sound file that can be read");
        if (ok.failed())
            return juce::Result::fail (name + " " + ok.getErrorMessage() + ".");
        seconds += (double) a.x.size() / a.rate;
        if (seconds > kLongest)
            return juce::Result::fail ("More than an hour of recordings: please choose the best ones.");
        kept.push_back ({ name, {}, (double) a.x.size() / a.rate });
        audio.push_back (std::move (a));
        return keepGoing (0.1 * (double) audio.size() / (double) total, "Reading " + name) ? juce::Result::ok() : juce::Result::fail ("Stopped.");
    };
    for (const auto& f : o.files)
        if (const auto r = take (formats.createReaderFor (f), f.getFileName()); r.failed())
            return r;
    for (const auto& k : o.recordings)
        if (const auto r = take (formats.createReaderFor (std::make_unique<juce::MemoryInputStream> (k.flac, false)), k.name); r.failed())
            return r;
    if (o.captured.getNumSamples() > 0)
    {
        Audio a;
        a.rate = o.capturedRate;
        a.x.assign (o.captured.getReadPointer (0), o.captured.getReadPointer (0) + o.captured.getNumSamples());
        kept.push_back ({ "recorded in ZYGOTE VOICE", {}, (double) a.x.size() / a.rate });
        audio.push_back (std::move (a));
    }
    if (audio.empty())
        return juce::Result::fail ("There is no recording to make a voice from.");

    // 2. Analysis, the same as for every sound that is converted later.
    std::vector<voice::ReferenceTake> takes (audio.size());
    for (std::size_t i = 0; i < audio.size(); ++i)
    {
        if (! keepGoing (0.1 + 0.4 * (double) i / (double) audio.size(), "Analysing " + kept[i].name))
            return juce::Result::fail ("Stopped.");
        voice::TrackSettings s;
        s.lowestHz = 60.0;
        voice::analyseRecording (audio[i].x.data(), (int) audio[i].x.size(), audio[i].rate, s, takes[i].track);
        if (const auto& high = nets.setups()[(std::size_t) voice::Quality::High]; high.core != nullptr && ! high.core->finish.surface.empty())
            takes[i].surface = large::surfaceOf (audio[i].x, audio[i].rate, takes[i].track);
    }
    std::vector<const voice::Track*> tracks;
    for (const auto& t : takes)
        tracks.push_back (&t.track);
    voice::VoiceNormal normal;
    if (! voice::normalOf (tracks, normal))
        return juce::Result::fail ("There is too little voice in these recordings.");

    // 3. One operator per quality; qualities that share their networks share the work. A build without networks for the light engine still makes voices for the natural
    // one, which wants nothing but the recordings.
    const auto& setups = nets.setups();
    std::shared_ptr<const voice::VoiceModel> best;
    voice::FitReport fit;
    std::string error;
    const auto facts = factsOf (takes, normal);
    if (! nets.ready() && facts.voicedSeconds < 0.7)
        return juce::Result::fail ("There is too little voice in this recording: at least one second is needed, ten are better.");
    for (int q = 0; q < (nets.ready() ? voice::kNumQualities : 0); ++q)
    {
        const auto& s = setups[(std::size_t) q];
        int same = -1;
        for (int k = 0; k < q; ++k)
            if (setups[(std::size_t) k].listener == s.listener && setups[(std::size_t) k].core == s.core)
                same = k;
        if (same >= 0)
        {
            o.voice.models[(std::size_t) q] = o.voice.models[(std::size_t) same];
            continue;
        }
        const double from = 0.5 + 0.4 * q / voice::kNumQualities, share = 0.4 / voice::kNumQualities;
        if (! keepGoing (from, "Listening"))
            return juce::Result::fail ("Stopped.");
        for (auto& t : takes)
            t.content = voice::listen (s.listener, t.track, normal.top);
        fit = {};
        const auto m = voice::buildVoice (s.core, takes, o.hold, error, [&] (double p) { return keepGoing (from + share * (0.4 + 0.6 * p), p < 0.8 ? "Fitting the voice" : "Testing it on sentences it has not heard"); }, &fit);
        if (m == nullptr)
            return juce::Result::fail (error);
        o.voice.models[(std::size_t) q] = storeModel (*m);
        best = m;
    }
    o.voice.report = examine (audio, takes, best != nullptr ? *best : facts);
    o.voice.report.fit = fit; // of the best quality
    if (fit.measured && fit.doubling > 0.15)
        o.voice.report.advice.add ("Twice as much material would bring it closer: the last doubling was worth " + juce::String (fit.doubling, 1) + " dB.");
    else if (fit.measured)
        o.voice.report.advice.add ("More material of the same kind would hardly change it.");
    o.voice.networks = nets.revision();

    // 4. The recordings stay with the voice on this computer: other networks will want to hear them again.
    for (std::size_t i = 0; i < audio.size(); ++i)
    {
        if (! keepGoing (0.9 + 0.08 * (double) i / (double) audio.size(), "Saving"))
            return juce::Result::fail ("Stopped.");
        kept[i].flac = encode (audio[i]);
    }
    o.voice.recordings = std::move (kept);
    if (o.voice.id.isEmpty())
        o.voice.id = juce::Uuid().toDashedString();
    if (o.voice.created.isEmpty())
        o.voice.created = juce::Time::getCurrentTime().toISO8601 (true);
    if (o.voice.kind.isEmpty())
        o.voice.kind = o.voice.report.seconds >= 180.0 && fit.measured ? "trained" : (audio.size() > 1 ? "several references" : "zero-shot");
    o.voice.appVersion = ZYGOTE_VERSION_STRING;
    if (o.target == juce::File())
        return juce::Result::ok();
    (void) o.target.getParentDirectory().createDirectory();
    const auto r = o.voice.write (o.target);
    keepGoing (1.0, "Done");
    return r;
}
} // namespace zygote::voices
