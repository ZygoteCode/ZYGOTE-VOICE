#include "DSP/Engine/Pipeline.h"

#include "DSP/Core/Kernels.h"
#include "DSP/Representation/PlainSpectrum.h"

#include <algorithm>
#include <cmath>

namespace zygote::voice
{
// ---- pitch ------------------------------------------------------------------------------------------------

void RecentPitch::add (double seconds, double f0, bool voiced, double voicing) noexcept
{
    auto& d = data[(std::size_t) (total++ & (kSize - 1))];
    d.voiced = voiced && f0 > 0.0;
    d.logF0 = d.voiced ? std::log2 (f0) : 0.0;
    d.seconds = seconds;
    d.voicing = voicing;
}

/** Straight lines between the voiced decisions around `from`; where the voice ends, its last pitch. */
double RecentPitch::logPitch (std::int64_t from, double t) const noexcept
{
    const std::int64_t oldest = std::max<std::int64_t> (0, total - kSize);
    std::int64_t i = from;
    if (t >= get (i).seconds)
        while (i + 1 < total && get (i + 1).voiced && get (i + 1).seconds <= t)
            ++i;
    else
        while (i > oldest && get (i - 1).voiced && get (i).seconds > t)
            --i;
    const auto& a = get (i);
    if (t > a.seconds && i + 1 < total && get (i + 1).voiced)
    {
        const auto& b = get (i + 1);
        return a.logF0 + (t - a.seconds) / (b.seconds - a.seconds) * (b.logF0 - a.logF0);
    }
    return a.logF0;
}

PitchCurve::Point RecentPitch::at (double t, double reach) const noexcept
{
    PitchCurve::Point p;
    if (total == 0)
        return p;
    const std::int64_t oldest = std::max<std::int64_t> (0, total - kSize);
    std::int64_t i = total - 1;
    while (i > oldest && get (i).seconds > t)
        --i;
    if (i + 1 < total && get (i + 1).seconds - t < t - get (i).seconds)
        ++i;
    p.voicing = get (i).voicing;
    if (! get (i).voiced)
        return p;
    const double middle = logPitch (i, t);
    p.f0 = std::exp2 (middle);
    const double h = std::clamp (0.6 * RepAnalyzer::halfFrame (p.f0), 0.005, reach);
    const double before = logPitch (i, t - h), after = logPitch (i, t + h);
    p.slope = (after - before) / (2.0 * h);
    p.curve = (after - 2.0 * middle + before) / (h * h);
    if (std::abs (p.slope) > 12.0 || std::abs (p.curve) > 1000.0)
        p.slope = p.curve = 0.0;
    return p;
}

PitchCurve::Point guided (PitchCurve::Point p, double seconds, const std::vector<PitchHint>& hints) noexcept
{
    if (hints.empty())
        return p;
    const auto last = (std::ptrdiff_t) hints.size() - 1;
    const auto at = [&] (std::ptrdiff_t i) -> const PitchHint& { return hints[(std::size_t) std::clamp<std::ptrdiff_t> (i, 0, last)]; };
    const auto i = (std::ptrdiff_t) std::llround (100.0 * seconds);
    const auto& h = at (i);
    if (p.f0 > 0.0)
    {
        if (h.sure < 0.01f && at (i - 1).sure < 0.01f && at (i + 1).sure < 0.01f)
            return { 0.0, 0.0, 0.0, p.voicing };
        if (h.hz > 0.0f && h.sure > 0.5f)
        {
            const double octaves = std::log2 ((double) h.hz / p.f0), whole = std::round (octaves);
            if (whole != 0.0 && std::abs (octaves - whole) < 0.15)
                p.f0 *= std::exp2 (whole); // slope and curve are in octaves: they stay
        }
        return p;
    }
    // Nothing found where the other one is certain, before and after too.
    const auto &a = at (i - 1), &b = at (i + 1);
    if (h.sure > 0.7f && a.sure > 0.7f && b.sure > 0.7f && h.hz > 0.0f && a.hz > 0.0f && b.hz > 0.0f && std::abs (std::log2 ((double) b.hz / a.hz)) < 0.2)
    {
        p.f0 = h.hz;
        p.slope = std::log2 ((double) b.hz / a.hz) / 0.02;
        p.curve = 0.0;
        p.voicing = h.sure;
    }
    return p;
}

// ---- voices -----------------------------------------------------------------------------------------------

void VoiceMix::prepare (const CoreNet& c)
{
    mixed = {};
    mixed.vector.assign ((std::size_t) c.voiceWidth, 0.0f);
    mixed.matrix.assign ((std::size_t) (kEnvelope * (c.featureCount + 1)), 0.0f);
    mixed.surface.assign (c.finish.surface.size(), 0.0f);
    mixed.doubt.assign ((std::size_t) ((c.featureCount + 1) * (c.featureCount + 2) / 2), 0.0f);
    mixed.steering.multiply.assign ((std::size_t) c.width * c.blocks.size(), 1.0f);
    mixed.steering.add.assign ((std::size_t) c.width * c.blocks.size(), 0.0f);
    lastA = lastB = 0;
    lastBlend = -1.0;
    filled = false;
}

void VoiceMix::set (const VoiceModel* a, const VoiceModel* b, double blend) noexcept
{
    if (a == nullptr)
    {
        a = b;
        b = nullptr;
    }
    if (b == nullptr)
        blend = 0.0;
    first = a;
    other = b;
    const auto serialOf = [] (const VoiceModel* v) { return v != nullptr ? v->serial : 0; };
    if (serialOf (a) == lastA && serialOf (b) == lastB && blend == lastBlend)
        return;
    lastA = serialOf (a);
    lastB = serialOf (b);
    lastBlend = blend;
    filled = a != nullptr && a->core != nullptr && a->matrix.size() == mixed.matrix.size() && a->steering.add.size() == mixed.steering.add.size()
             && (b == nullptr || (b->core == a->core && b->matrix.size() == a->matrix.size()));
    if (! filled)
        return;
    const auto x = (float) blend;
    const auto line = [x] (const std::vector<float>& p, const std::vector<float>* q, std::vector<float>& out) {
        if (q == nullptr || x == 0.0f)
            std::copy (p.begin(), p.end(), out.begin());
        else
            for (std::size_t i = 0; i < out.size(); ++i)
                out[i] = p[i] + x * ((*q)[i] - p[i]);
    };
    // The pointer is not owned here: the audio thread must neither count references nor free anything.
    if (mixed.core.get() != a->core.get())
        mixed.core = std::shared_ptr<const CoreNet> (std::shared_ptr<const CoreNet> {}, a->core.get());
    line (a->matrix, b != nullptr ? &b->matrix : nullptr, mixed.matrix);
    line (a->doubt, b != nullptr ? &b->doubt : nullptr, mixed.doubt);
    if (a->surface.size() == mixed.surface.size())
        line (a->surface, b != nullptr && b->surface.size() == mixed.surface.size() ? &b->surface : nullptr, mixed.surface);
    else
        std::fill (mixed.surface.begin(), mixed.surface.end(), 0.0f); // a voice that was made without one
    line (a->steering.multiply, b != nullptr ? &b->steering.multiply : nullptr, mixed.steering.multiply);
    line (a->steering.add, b != nullptr ? &b->steering.add : nullptr, mixed.steering.add);
    mixed.normal = a->normal;
    mixed.middle = a->middle;
    if (b != nullptr)
    {
        for (std::size_t i = 0; i < mixed.middle.size(); ++i)
            mixed.middle[i] += x * (b->middle[i] - mixed.middle[i]);
        const auto mid = [blend] (double p, double q) { return p + blend * (q - p); };
        const auto &p = a->normal, &q = b->normal;
        mixed.normal = { mid (p.top, q.top), mid (p.mu, q.mu), mid (p.sd, q.sd), mid (p.clear, q.clear), mid (p.clearSpread, q.clearSpread), mid (p.tilt, q.tilt), mid (p.tiltSpread, q.tiltSpread) };
    }
}

void VoiceMix::lean (const std::array<float, (std::size_t) kContent>& content, bool voiced, float share, std::array<float, (std::size_t) kContent>& out) const noexcept
{
    first->memory.lean (content.data(), voiced, share, out.data());
    if (other == nullptr || lastBlend <= 0.0)
        return;
    std::array<float, (std::size_t) kContent> second;
    other->memory.lean (content.data(), voiced, share, second.data());
    for (std::size_t c = 0; c < out.size(); ++c)
        out[c] += (float) lastBlend * (second[c] - out[c]);
}

void VoiceMix::answer (const float* features, const float* content, double sounding, Movement& movement, std::array<float, (std::size_t) kEnvelope>& out) const noexcept
{
    const auto& core = *mixed.core;
    mixed.tell (features, out.data());
    const auto x = (float) lastBlend;
    first->memory.recall (content, core.finish.amount, core.finish.reach, 1.0f - x, out.data());
    if (other != nullptr)
        other->memory.recall (content, core.finish.amount, core.finish.reach, x, out.data());
    finishAnswer (core, mixed.middle.data(), sounding, movement, out);
}

// ---- rings ------------------------------------------------------------------------------------------------

void Pipeline::Ring::prepare (int least, bool readable)
{
    size = 1024;
    while (size < least)
        size *= 2;
    data.assign ((std::size_t) (readable ? 2 * size : size), 0.0f);
}

void Pipeline::Ring::write (std::int64_t at, const float* x, int n) noexcept
{
    for (int i = 0; i < n; ++i)
    {
        const auto p = (std::size_t) ((at + i) & (size - 1));
        data[p] = data[p + (std::size_t) size] = x[i];
    }
}

void Pipeline::Ring::add (std::int64_t at, const float* x, int n) noexcept
{
    for (int i = 0; i < n; ++i)
        data[(std::size_t) ((at + i) & (size - 1))] += x[i];
}

void Pipeline::Ring::take (std::int64_t at, float* out, int n) noexcept
{
    for (int i = 0; i < n; ++i)
    {
        const auto p = (std::size_t) ((at + i) & (size - 1));
        out[i] = data[p];
        data[p] = 0.0f;
    }
}

// ---- pipeline ---------------------------------------------------------------------------------------------

void Pipeline::prepare (double sampleRate, const QualitySetup& s, bool restore)
{
    setup = s;
    restoring = restore;
    fs = sampleRate;
    analyzer = std::make_unique<tune::PitchAnalyzer>();
    tune::PitchAnalyzerSettings a;
    a.minHz = setup.lowestHz;
    a.maxHz = setup.highestHz;
    a.lookaheadFrames = setup.pitchLookahead;
    analyzer->prepare (fs, a);
    rep.prepare (fs);
    decomposer.prepare (fs);
    const double t = kFrameSeconds * fs;
    const int reach = rep.reach (setup.lowestHz);
    // A frame waits for the pitch a little beyond its centre, and for the samples of its window.
    patience = std::max (analyzer->getAnalysisDelaySamples() + analyzer->getHopInputSamples() + (int) std::ceil (setup.slopeReach * fs),
                         setup.quick ? (int) std::ceil (1.05 * rep.shortReach (0.98 * setup.lowestHz)) : reach) + 1;
    slots.assign ((std::size_t) kSlots, {});
    const int second = (int) fs;
    input.prepare (second + 2 * reach + patience, true);
    restRing.prepare (second + 2 * reach + patience, true);
    breathRing.prepare (second + 2 * reach + patience, true);
    scratch.assign ((std::size_t) (8 * t + 8192), 0.0f);
    half = scratch;
    soon = behind = menderPieces = listenerPieces = corePieces = 0;
    if (restoring && setup.mender != nullptr)
    {
        soon = behind = setup.mender->lookahead;
        mender.prepare (setup.mender);
        menderPieces = (int) setup.mender->blocks.size();
    }
    if (setup.ready())
    {
        soon += setup.listener->lookahead + setup.core->lookahead;
        listener.prepare (setup.listener);
        listenerPieces = (int) setup.listener->blocks.size();
        corePieces = (int) setup.core->blocks.size();
    }
    for (auto& l : lanes)
    {
        l.synth.prepare (fs, setup.quick);
        if (setup.ready())
        {
            l.mix.prepare (*setup.core);
            l.core.prepare (setup.core);
        }
    }
    if (setup.ready())
        for (auto& s_ : slots)
            for (auto& f : s_.features)
                f.assign ((std::size_t) setup.core->featureCount, 0.0f);
    // The windows of the rest reach half their length into the future of the frame at hand.
    ahead = std::max (soon, (int) std::ceil (0.5 * lanes[0].synth.shaper.size() / t));
    pieces = 1 + 1 + menderPieces + 1 + listenerPieces + 1 + kLanes * (corePieces + 3);
    schedule.assign ((std::size_t) pieces, 0);
    // Everything of frame f is done half a frame after it could be begun; it completes the output up to half a window before
    // the centre of frame f - ahead.
    delay = patience + (int) std::ceil ((ahead + 1.5) * t) + lanes[0].synth.shaper.size() / 2 + 2;
    for (auto& l : lanes)
    {
        l.partials.prepare (delay + (int) (4.0 * t) + lanes[0].synth.shaper.size() + 1024, false);
        l.rest.prepare (delay + (int) (4.0 * t) + lanes[0].synth.shaper.size() + 1024, false);
    }
    // Tables that live inside functions are made at the first call: here, not on the audio thread.
    (void) bandAxis();
    (void) BandAxis::position (1000.0);
    Envelope e;
    e.clear();
    (void) loudnessOf (e, 100.0);
    (void) styleOf (e, 100.0);
    MaterialObserver().add (100.0);
    PerformanceReader reader;
    std::array<float, (std::size_t) kPerformance> p {};
    reader.read (100.0, 0.0, 1.0, -20.0, {}, {}, 100.0, p);
    EnvelopeMap map;
    map.reset();
    map.map (e, -20.0, -20.0, true, {}, 0.0f, 100.0, {}, e);
    (void) kernels();
    (void) bandCosines();
    std::array<float, (std::size_t) kBands> plain;
    plainOf (e, 100.0, plain);
    picture.see (e, plain, 100.0, 1.0, -20.0, -20.0, looked.data());
    Restorer().mend (e, { 100.0, -20.0, -20.0 }, nullptr, nullptr, { true, 1.0, 1.0, 1.0 }, e);
    VoiceMemory memory;
    memory.store ({ {} }, { 127 }, std::vector<float> ((std::size_t) kEnvelope, 0.0f));
    std::array<float, (std::size_t) kContent> silence {};
    std::array<float, (std::size_t) kEnvelope> y {};
    memory.recall (silence.data(), 1.0f, 1.0f, 1.0f, y.data());
    forgetSource();
    reset();
}

void Pipeline::forgetSource() noexcept
{
    profile.reset();
    material.reset();
    normal = {};
}

void Pipeline::learnFrom (const Pipeline& other) noexcept
{
    profile = other.profile;
    material = other.material;
    normal = other.normal;
    for (std::size_t l = 0; l < lanes.size(); ++l)
    {
        lanes[l].octaves = other.lanes[l].octaves;
        lanes[l].moved = other.lanes[l].moved;
    }
}

void Pipeline::reset() noexcept
{
    if (analyzer == nullptr)
        return;
    analyzer->reset();
    pitch.reset();
    decomposer.reset();
    listener.reset();
    mender.reset();
    picture.reset();
    restorer.reset();
    for (auto& s : slots)
    {
        s.frame = -1;
        s.partials.silence();
        s.partials.f0 = s.partials.slope = s.partials.phase = s.partials.seconds = 0.0;
        s.envelope.clear();
        s.mended.clear();
        s.recorded = s.loudness = -120.0f;
        for (auto& g : s.gains)
            g.fill (0.0f);
        for (auto& g : s.fresh)
            g.fill (-200.0f);
        s.lost = {};
        s.answered = {};
    }
    input.clear();
    restRing.clear();
    breathRing.clear();
    breath.reset();
    for (auto& l : lanes)
    {
        l.reader.reset();
        l.map.reset();
        l.synth.reset();
        l.core.reset();
        l.movement.reset();
        l.partials.clear();
        l.rest.clear();
        l.rendered = 0;
        l.begun = l.on = l.asked = l.moved = false;
        l.waited = l.running = 0;
    }
    now = frame = 0;
    working = false;
    pieceDone = pieces;
    due = (std::int64_t) std::llround (0.5 * kFrameSeconds * fs) + patience;
    shown = {};
}

void Pipeline::process (const float* voice, float* const* partials, float* const* rest, int n) noexcept
{
    int done = 0;
    while (done < n)
    {
        // Up to the next moment at which something has to happen.
        const std::int64_t next = working ? std::min (due, schedule[(std::size_t) pieceDone]) : due;
        const int count = (int) std::clamp<std::int64_t> (next - now, 0, n - done);
        if (count > 0)
        {
            input.write (now, voice + done, count);
            tune::PitchFrame f;
            for (int i = 0; i < count; ++i)
            {
                analyzer->pushSample (voice[done + i]);
                while (analyzer->popFrame (f))
                    pitch.add ((double) f.centreSample / fs, f.f0Hz, f.voiced, f.voicing);
            }
            const std::int64_t at = now - delay;
            const int early = (int) std::clamp<std::int64_t> (-at, 0, count); // before the first sample there is silence
            for (int l = 0; l < kLanes; ++l)
            {
                auto& lane = lanes[(std::size_t) l];
                if (partials[l] == nullptr)
                    continue;
                std::fill_n (partials[l] + done, early, 0.0f);
                std::fill_n (rest[l] + done, early, 0.0f);
                lane.partials.take (at + early, partials[l] + done + early, count - early);
                lane.rest.take (at + early, rest[l] + done + early, count - early);
            }
            now += count;
            done += count;
        }
        while (working && now >= schedule[(std::size_t) pieceDone])
        {
            piece (pieceDone++);
            working = pieceDone < pieces;
        }
        if (now >= due)
        {
            while (working) // a frame is always finished before the next one begins
            {
                piece (pieceDone++);
                working = pieceDone < pieces;
            }
            startFrame();
        }
    }
}

/** The saved profile, if it was learnt from the same kind of sound: a restored voice has another normal than its recording. */
const KnownSource* Pipeline::known() const noexcept { return settings.profile != nullptr && settings.profile->restored == restoring ? settings.profile : nullptr; }

bool Pipeline::samePerson() const noexcept { return restoring && settings.parameters.on (Param::SamePerson); }

bool Pipeline::singing() const noexcept
{
    const int asked = settings.parameters.choice (Param::Material);
    return asked == 0 ? ! material.speaking() : asked == 2; // in doubt the key is kept
}

/** Microseconds, measured once on the reference processor (Ryzen 5 3600, 44.1 kHz): only their relation matters. */
double Pipeline::costOf (int p) const noexcept
{
    if (p == 0)
        return 80.0;
    if (p == 1)
        return 42.0;
    p -= 2;
    if (p < menderPieces)
        return 4.1e-4 * setup.mender->width * setup.mender->width;
    p -= menderPieces;
    if (p == 0)
        return restoring ? 18.0 : 3.0;
    p -= 1;
    if (p < listenerPieces)
        return 4.1e-4 * setup.listener->width * setup.listener->width;
    p -= listenerPieces;
    if (p == 0)
        return setup.ready() ? 6.0 : 0.0;
    p -= 1;
    const int perLane = corePieces + 3, lane = p / perLane, step = p % perLane;
    if (! settings.lane[(std::size_t) lane].on)
        return 0.0;
    const bool voice = setup.ready() && (settings.lane[(std::size_t) lane].voice != nullptr || settings.lane[(std::size_t) lane].second != nullptr);
    if (step == 0)
        return voice ? 22.0 : 1.0; // half of it looks for neighbours in the memory of a voice
    if (step <= corePieces)
        return voice ? 4.1e-4 * setup.core->width * setup.core->width : 0.0;
    return step == corePieces + 1 ? (voice ? 70.0 : 2.0) : 104.0;
}

void Pipeline::startFrame() noexcept
{
    working = true;
    pieceDone = 0;
    auto& s = slot (frame);
    s.frame = frame;
    s.centre = (std::int64_t) std::llround (((double) frame + 0.5) * kFrameSeconds * fs);
    ++frame;
    due = (std::int64_t) std::llround (((double) frame + 0.5) * kFrameSeconds * fs) + patience;
    if (frame == 1 && known() != nullptr)
        material.reset (true, known()->singing);
    weights = mapSettings (settings.parameters, singing());
    if (samePerson())
        weights.pitchMode = PitchMode::AsPerformed;
    // The pieces follow each other as their cost asks for, so that every block of the host carries the same load.
    double all = 0.0, before = 0.0;
    for (int p = 0; p < pieces; ++p)
        all += costOf (p);
    const double span = 0.5 * kFrameSeconds * fs / all;
    for (int p = 0; p < pieces; ++p)
    {
        schedule[(std::size_t) p] = now + (std::int64_t) (span * before);
        before += costOf (p);
    }
}

void Pipeline::piece (int p) noexcept
{
    const bool nets = setup.ready();
    if (p == 0)
        return analyse();
    if (p == 1)
        return takeApart();
    p -= 2;
    if (p < menderPieces)
        return mender.step (p);
    p -= menderPieces;
    if (p == 0)
        return understand();
    p -= 1;
    if (p < listenerPieces)
        return listening ? listener.step (p) : void();
    p -= listenerPieces;
    if (p == 0)
    {
        if (nets && listening)
        {
            const int at = listener.finish (contentNow.data());
            if (at >= 0)
            {
                const auto f = frame - 1 - behind - setup.listener->lookahead;
                if (f >= 0)
                    slot (f).content = contentNow;
            }
        }
        return;
    }
    p -= 1;
    const int perLane = corePieces + 3, lane = p / perLane, step = p % perLane;
    if (lane >= kLanes)
        return;
    if (step == 0)
        ask (lane);
    else if (step <= corePieces)
    {
        auto& l = lanes[(std::size_t) lane];
        if (l.asked)
            l.core.step (l.mix.mixed.steering, step - 1);
    }
    else if (step == corePieces + 1)
        answer (lane);
    else
        render (lane);
}

void Pipeline::analyse() noexcept
{
    auto& s = slot (frame - 1);
    s.pitch = pitch.at ((double) s.centre / fs, setup.slopeReach);
    if (settings.hints != nullptr)
        s.pitch = guided (s.pitch, (double) s.centre / fs, *settings.hints);
    const auto p = s.pitch;
    const std::int64_t from = s.centre - input.size / 2;
    const float* x = input.read (from) + input.size / 2;
    rep.analyse (x, p.f0, p.slope, p.curve, s.envelope, &s.partials, setup.quick ? (int) (now - s.centre) : 0);
    s.partials.seconds = (double) s.centre / fs;
    s.recorded = loudnessOf (s.envelope, p.f0);
    rep.plain (x, s.plain);
    material.add (p.f0);
}

/** What this frame was before the damage, and what is said in it. Everything from here on is about the voice, not the recording. */
void Pipeline::understand() noexcept
{
    const std::int64_t f = frame - 1 - behind;
    const float *change = nullptr, *doubt = nullptr;
    if (menderPieces > 0 && mender.finish (advice.data()) >= 0)
    {
        change = advice.data();
        doubt = change + kEnvelope;
    }
    listening = setup.ready() && f >= 0;
    if (f < 0)
        return;
    auto& s = slot (f);
    const double f0 = s.pitch.f0;
    if (restoring)
    {
        const auto& p = settings.parameters;
        const MendSettings how { true, p.unit (Param::Restore), p.unit (Param::Lost), p.unit (Param::Enhance) };
        restorer.mend (s.envelope, { f0, s.recorded, normal.top, normal.mu, singing(), known() != nullptr ? &known()->colour : nullptr }, change, doubt, how, s.mended);
        if (doubt != nullptr)
            std::copy_n (doubt, kEnvelope, s.doubt.begin());
        s.loudness = loudnessOf (s.mended, f0);
        // The third spectrum moves by what the other two moved it: where nothing was repaired it stays the measured one.
        std::array<float, (std::size_t) kBands> before, after;
        plainOf (s.envelope, f0, before);
        plainOf (s.mended, f0, after);
        for (std::size_t b = 0; b < after.size(); ++b)
            s.plain[b] = std::max (s.plain[b], before[b] - 20.0f) + after[b] - before[b];
    }
    else
    {
        s.mended = s.envelope;
        s.loudness = s.recorded;
    }
    s.style = f0 > 0.0 ? styleOf (s.mended, f0) : FrameStyle {};
    profile.add (f0, s.loudness, s.style);
    normal = known() != nullptr ? known()->normal : profile.normal();
    if (setup.ready())
    {
        ListenerNet::see (s.mended, s.plain, f0, s.pitch.voicing, s.loudness, normal.top, heard.data());
        listener.begin (heard.data());
    }
}

void Pipeline::takeApart() noexcept
{
    auto& s = slot (frame - 1);
    const std::int64_t from = frame >= 2 ? slot (frame - 2).centre : 0;
    const int n = std::min ((int) (s.centre - from), (int) half.size());
    if (n > 0)
    {
        decomposer.frame (s.partials, s.path, input.read (from), half.data(), n);
        restRing.write (from, half.data(), n);
        breath.fill (s.path, frame >= 2 && slot (frame - 2).pitch.f0 > 0.0 && s.pitch.f0 > 0.0, half.data(), n);
        breathRing.write (from, half.data(), n);
    }
    if (menderPieces > 0)
    {
        picture.see (s.envelope, s.plain, s.pitch.f0, s.pitch.voicing, s.recorded, normal.top, looked.data());
        mender.begin (looked.data());
    }
}

double Pipeline::pitchFor (int lane, std::int64_t f) noexcept
{
    // The frames around f, as far as they are known already.
    double x[2 * PitchMap::kReach + 1];
    int count = 0, middle = 0;
    for (std::int64_t i = std::max<std::int64_t> (0, f - PitchMap::kReach); i <= std::min (f + PitchMap::kReach, frame - 1); ++i)
    {
        if (i == f)
            middle = count;
        const auto& s = slot (i);
        x[count++] = s.pitch.f0 > 0.0 ? std::log2 (s.pitch.f0) : 0.0;
    }
    return PitchMap::map (x, middle, count, weights, normal, lanes[(std::size_t) lane].mix.mixed.normal, slot (f).octaves[(std::size_t) lane]);
}

void Pipeline::ask (int lane) noexcept
{
    auto& l = lanes[(std::size_t) lane];
    const auto& wanted = settings.lane[(std::size_t) lane];
    const bool nets = setup.ready();
    if (nets)
        l.mix.set (wanted.voice, wanted.second, wanted.blend);
    if (wanted.on && ! l.on)
    {
        // Switched on in the middle of a phrase: nothing of an earlier time may sound.
        l.synth.reset();
        l.map.reset();
        l.begun = l.moved = false;
    }
    l.on = wanted.on;
    const std::int64_t f = frame - 1 - behind - (nets ? setup.listener->lookahead : 0);
    l.asked = nets && wanted.on && l.mix.valid() && f >= 0;
    if (! l.asked)
    {
        l.running = 0;
        if (nets)
        {
            l.core.reset(); // the first frame of a voice is the first frame of its phrase
            l.reader.reset();
        }
        return;
    }
    auto& s = slot (f);
    // The transposition as a whole moves in pauses, with a new note, or when it has waited for half a second: a voice that is still
    // being learnt must not glide.
    const double extra = wanted.extra / 12.0, at = l.octaves - extra;
    const double octaves = transposition (weights, normal, l.mix.mixed.normal, l.moved ? &at : nullptr) + extra;
    const double before = f > 0 ? slot (f - 1).pitch.f0 : 0.0;
    const bool newNote = s.pitch.f0 > 0.0 && before > 0.0 && std::abs (std::log2 (s.pitch.f0 / before)) > 0.04;
    l.waited = std::abs (octaves - l.octaves) > 0.04 ? l.waited + 1 : 0;
    if (s.pitch.f0 <= 0.0 || ! l.moved || (l.waited > 0 && newNote) || l.waited > 43)
    {
        l.octaves = octaves;
        l.moved = true;
        l.waited = 0;
    }
    s.octaves[(std::size_t) lane] = l.octaves;
    const double sounding = pitchFor (lane, f); // as far as the future is known now; answer() knows more of it
    CoreInput in;
    l.mix.lean (s.content, s.pitch.f0 > 0.0, (float) settings.parameters.unit (Param::Accent), s.said[(std::size_t) lane]);
    in.content = s.said[(std::size_t) lane];
    l.reader.read (s.pitch.f0, s.pitch.slope, s.pitch.voicing, s.loudness, s.style, normal, sounding > 0.0 ? std::exp2 (sounding) : 0.0, in.performance);
    weighPerformance (in.performance, sounding, weights, l.mix.mixed.normal);
    l.core.begin (&in);
}

void Pipeline::answer (int lane) noexcept
{
    auto& l = lanes[(std::size_t) lane];
    const auto at = (std::size_t) lane;
    if (const std::int64_t g = frame - 1 - soon; g >= 0)
        slot (g).answered[at] = l.asked && l.core.finish (slot (g).features[at].data()) >= 0;
    const std::int64_t f = frame - 1 - ahead;
    if (f < 0)
        return;
    auto& s = slot (f);
    float confidence = 0.0f, texture = 1.0f;
    const bool voiced = s.pitch.f0 > 0.0;
    if (l.asked)
    {
        // The settings may have changed since this frame was begun, and a voice that has been put aside is gone.
        const auto& wanted = settings.lane[at];
        l.mix.set (wanted.voice, wanted.second, wanted.blend);
        l.asked = l.mix.valid();
    }
    if (l.asked && s.answered[at])
    {
        const double sounding = s.sounding[(std::size_t) lane] = pitchFor (lane, f);
        l.target.f0 = voiced ? std::exp2 (sounding) : 0.0;
        double slope = s.pitch.slope; // octaves per second
        if (voiced && ! PitchMap::untouched (weights, normal, l.mix.mixed.normal))
        {
            // Another movement has another slope: from the frames next to it, moved the same way.
            const auto next = [&] (std::int64_t i, double& value, double& seconds) {
                if (i < 0 || i >= frame || slot (i).pitch.f0 <= 0.0 || std::abs (std::log2 (slot (i).pitch.f0 / s.pitch.f0)) > 0.25)
                    return;
                auto& other = slot (i);
                const double kept = other.octaves[(std::size_t) lane];
                other.octaves[(std::size_t) lane] = s.octaves[(std::size_t) lane];
                value = pitchFor (lane, i);
                other.octaves[(std::size_t) lane] = kept;
                seconds = (double) (other.centre - s.centre) / fs;
            };
            double a = sounding, ta = 0.0, b = sounding, tb = 0.0;
            next (f - 1, a, ta);
            next (f + 1, b, tb);
            slope = tb > ta ? (b - a) / (tb - ta) : 0.0;
        }
        l.target.slope = voiced ? l.target.f0 * 0.693147180559945 * slope : 0.0;
        l.mix.answer (s.features[at].data(), s.said[at].data(), l.target.f0, l.movement, l.reply);
        confidence = l.mix.mixed.confidence (s.features[at].data());
        if (samePerson() && menderPieces > 0 && lane == 0)
            for (std::size_t i = 0; i < l.reply.size(); ++i)
            {
                // Two witnesses of the same voice: what is left of the recording, and how this person says it otherwise. Each by how sure it is.
                const float mended = (i < (std::size_t) kBands ? s.mended.harmonic[i] : s.mended.noise[i - (std::size_t) kBands]) - s.loudness;
                const float v = std::exp (s.doubt[i]), usual = i < (std::size_t) kBands ? 50.0f : 100.0f; // dB squared, docs/validation/results.md
                l.reply[i] = (mended * usual + l.reply[i] * v) / (usual + v);
            }
        l.map.map (s.mended, s.loudness, normal.top, voiced, l.reply, confidence, l.target.f0, weights, l.target.envelope);
        // Without a conversion the fine structure is all there: nothing may change then.
        texture = (float) (1.0 - weights.similarity * (1.0 - settings.parameters.unit (Param::Texture)));
        ++l.running;
    }
    else
    {
        l.movement.reset();
        l.target.f0 = s.partials.f0;
        l.target.slope = s.partials.slope;
        l.target.envelope = s.mended;
    }
    l.synth.setTexture (texture);
    if (settings.keep != nullptr && (lane == 0 || l.on)) // files only: this may take memory
    {
        auto& all = (*settings.keep)[at];
        all.resize ((std::size_t) f + 1);
        all.back() = l.target;
        if (l.target.f0 <= 0.0)
            all.back().slope = 0.0;
        if (settings.surfaces != nullptr)
        {
            auto& s2 = (*settings.surfaces)[at];
            s2.resize ((std::size_t) f + 1, {});
            if (l.asked && s.answered[at] && ! l.mix.mixed.surface.empty())
            {
                l.mix.mixed.show (s.features[at].data(), s2.back());
                for (auto& x : s2.back())
                    x *= (float) weights.similarity;
            }
        }
    }
    if (lane == 0)
    {
        shown.sourceF0 = s.pitch.f0;
        shown.targetF0 = l.target.f0;
        shown.loudness = s.loudness;
        shown.confidence = confidence;
        shown.singing = singing();
        shown.heardSinging = material.singing();
        shown.heardSpeech = material.speaking();
        shown.identity = l.map.identity();
        shown.drift = l.map.drift();
        shown.heldShare = material.heldShare();
        shown.learnt = profile.seconds();
        shown.normal = normal;
        shown.source = s.envelope;
        shown.target = l.target.envelope;
        shown.correction = restorer.correction();
        shown.edge = restoring ? restorer.edge() : 0.0;
        shown.colour = restorer.heard();
        shown.frame = f;
    }
}

void Pipeline::render (int lane) noexcept
{
    auto& l = lanes[(std::size_t) lane];
    const std::int64_t f = frame - 1 - ahead;
    if (f < 0 || (lane > 0 && ! settings.lane[(std::size_t) lane].on))
        return;
    auto& s = slot (f);
    static constexpr PartialFrame nothing {};
    const auto& before = f > 0 ? slot (f - 1) : s;
    const std::int64_t from = f > 0 ? before.centre : 0;
    const int n = std::min ((int) (s.centre - from), (int) scratch.size());
    if (n > 0)
    {
        std::fill_n (scratch.begin(), n, 0.0f);
        l.synth.partials (f > 0 ? before.partials : nothing, s.partials, s.path, s.envelope, l.target, scratch.data(), n);
        l.partials.add (from, scratch.data(), n);
    }
    auto& gains = s.gains[(std::size_t) lane];
    DirectSynth::gainsFor (s.envelope, l.target.envelope, gains);
    s.lost[(std::size_t) lane] = l.synth.newBreathFor (s.envelope, l.target.envelope, s.fresh[(std::size_t) lane]);
    const bool lost = s.lost[(std::size_t) lane] || (f > 0 && before.lost[(std::size_t) lane]);
    // Every window of the rest whose middle is not later than this frame.
    const int size = l.synth.shaper.size(), hop = l.synth.shaper.hop();
    const std::int64_t first = f > 0 ? (from + hop - 1) / hop * hop : -size / 2; // the very first samples need the windows before them too
    NoiseShaper::Gains g;
    for (std::int64_t m = l.begun ? std::max (first, l.rendered + hop) : first; m <= s.centre; m += hop)
    {
        const auto& old = f > 0 ? before.gains[(std::size_t) lane] : gains;
        const float u = s.centre > from ? (float) std::clamp ((double) (m - from) / (double) (s.centre - from), 0.0, 1.0) : 1.0f;
        for (std::size_t b = 0; b < g.size(); ++b)
            g[b] = old[b] + u * (gains[b] - old[b]);
        std::fill_n (scratch.begin(), size, 0.0f);
        l.synth.shaper.window (restRing.read (m - size / 2), g, scratch.data());
        if (lost)
        {
            const auto &a = f > 0 ? before.fresh[(std::size_t) lane] : s.fresh[(std::size_t) lane], &b = s.fresh[(std::size_t) lane];
            for (std::size_t i = 0; i < g.size(); ++i)
                g[i] = a[i] + u * (b[i] - a[i]);
            l.synth.shaper.window (breathRing.read (m - size / 2), g, scratch.data());
        }
        // What lies before the beginning of time is never heard.
        const int skip = (int) std::max<std::int64_t> (0, size / 2 - m);
        l.rest.add (m - size / 2 + skip, scratch.data() + skip, size - skip);
        l.rendered = m;
        l.begun = true;
    }
}
} // namespace zygote::voice
