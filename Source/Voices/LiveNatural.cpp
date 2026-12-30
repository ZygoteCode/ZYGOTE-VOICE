#include "Voices/LiveNatural.h"

#include "Voices/NaturalVoices.h"

#include <algorithm>
#include <array>

namespace zygote::voices
{
namespace
{
/** Seconds that the work for a chunk may take; always one of these, so that a session finds its latency again. */
constexpr std::array<double, 18> kAllowances { 0.05, 0.06, 0.07, 0.08, 0.095, 0.11, 0.13, 0.15, 0.175, 0.2, 0.23, 0.27, 0.31, 0.36, 0.42, 0.5, 0.6, 0.8 };
constexpr double kUsually = 0.175; // as long as nobody knows
/** The same for a voice of RVC, whose chunks are much shorter: a card says one in fifteen milliseconds, a processor needs longer ones. */
constexpr std::array<double, 27> kRvcAllowances { 0.008, 0.01, 0.012, 0.015, 0.018, 0.022, 0.026, 0.031, 0.037, 0.044, 0.052, 0.062, 0.075, 0.09, 0.11, 0.13, 0.16, 0.2, 0.25, 0.31, 0.39, 0.5, 0.65, 0.85, 1.1, 1.5, 2.0 };
constexpr int kRvcChunks[] { 2, 3, 4, 5, 6, 8, 10, 15, 20, 30, 40, 60, 80, 100, 120, 160, 200, 273 }; // hundredths of a second
/** What is tried first, as long as nobody knows. A processor says a second of sound in half a second or more, so it needs long chunks and all of its time. */
constexpr int firstChunk (int card) { return card < 0 ? 100 : 3; }
constexpr double usualAllowance (int card) { return card < 0 ? 0.85 : 0.026; }
constexpr double shareOf (int card) { return card < 0 ? 0.8 : 0.6; } // of the time the work may take, no more

template <std::size_t N>
double noLessThan (const std::array<double, N>& steps, double needed)
{
    const auto it = std::find_if (steps.begin(), steps.end(), [needed] (double a) { return a >= needed; });
    return it == steps.end() ? steps.back() : *it;
}

/** Volume Envelope around an engine that does not know it: the loudness of the performer's last half second on what has been said. */
class Enveloped final : public large::Moments
{
public:
    Enveloped (std::unique_ptr<large::Moments> m, std::shared_ptr<const std::atomic<float>> k) : model (std::move (m)), keep (std::move (k)) {}
    [[nodiscard]] double rate() const override { return model->rate(); }
    [[nodiscard]] int step() const override { return model->step(); }
    [[nodiscard]] int reach() const override { return model->reach(); }
    [[nodiscard]] double heardRate() const override { return model->heardRate(); }
    bool next (const float* heard, float* said, std::string& error) override
    {
        if (! model->next (heard, said, error))
            return false;
        constexpr int kPart = 512; // the engine's own row, a little longer than a hundredth of a second
        const double k = keep->load (std::memory_order_relaxed);
        for (int at = 0; at + kPart <= step(); at += kPart)
        {
            double power = 0.0;
            for (int i = 0; i < kPart; ++i)
                power += (double) heard[at + i] * heard[at + i];
            follower.process (power / kPart, said + at, kPart, k);
        }
        return true;
    }
    bool settle (std::string& error) override { return model->settle (error); }
    void reset() override
    {
        follower.reset();
        model->reset();
    }

private:
    std::unique_ptr<large::Moments> model;
    std::shared_ptr<const std::atomic<float>> keep;
    large::LoudnessFollower follower;
};
} // namespace

double LiveNatural::roomier (double allowance, bool rvc) noexcept { return rvc ? noLessThan (kRvcAllowances, allowance + 1.0e-6) : noLessThan (kAllowances, allowance + 1.0e-6); }

/** A host gives and takes whole blocks: what is ready in the middle of one is heard with the next. So the time for the work is a whole number of them. */
double LiveNatural::inBlocks (double seconds) const
{
    const double one = (double) block / fs;
    return std::ceil (seconds / one - 1.0e-9) * one;
}

int LiveNatural::latencyOf (const Wish& w, int chunk, double allowance) const
{
    if (! w.rvc)
        return large::LiveStream::latencyFor (fs, 44100.0, w.size.chunk * 512, w.size.ahead * 512, allowance > 0.0 ? allowance : kUsually);
    const auto& kind = w.rvc->voice.kind;
    const int wide = w.rvc->size.chunk > 0 ? w.rvc->size.chunk : chunk > 0 ? chunk : w.rvc->found > 0 ? w.rvc->found : firstChunk (w.nets.card);
    return large::LiveStream::latencyFor (fs, kind.rate(), wide * kind.hop(), w.rvc->size.ahead * kind.hop(), inBlocks (allowance > 0.0 ? allowance : usualAllowance (w.nets.card)), 16000.0);
}

bool LiveNatural::uses (voice::Param p) noexcept
{
    using voice::Param;
    switch (p)
    {
        case Param::InputGain:
        case Param::OutputGain:
        case Param::Mix:
        case Param::Quality:
        case Param::Material:
        case Param::Bypass:
        case Param::Monitor:
        case Param::RestoreOn:
        case Param::SamePerson:
        case Param::ConvertOn:
        case Param::PitchMode:
        case Param::Transpose:
        case Param::Envelope:
        case Param::Expression: return true;
        default: return false;
    }
}

bool LiveNatural::usesForFiles (voice::Param p) noexcept
{
    using voice::Param;
    if (p == Param::Count)
        return false;
    const auto section = voice::paramInfo (p).section; // voices of RVC have settings of their own
    return uses (p) || p == Param::Similarity || p == Param::Emotion || p == Param::Breath || p == Param::Restore || section == voice::Section::Rvc || section == voice::Section::RvcFile;
}

LiveNatural::LiveNatural() : Thread ("ZYGOTE VOICE live") {}

LiveNatural::~LiveNatural()
{
    signalThreadShouldExit();
    notify();
    stopThread (60000);
}

bool LiveNatural::Wish::operator== (const Wish& o) const
{
    const bool there = nets.library == o.nets.library && nets.folder == o.nets.folder && nets.card == o.nets.card;
    if (rvc || o.rvc)
        return there && rvc == o.rvc;
    return there && voice == o.voice && mends == o.mends && ruined == o.ruined && size.chunk == o.size.chunk && size.ahead == o.size.ahead;
}

void LiveNatural::prepare (double sampleRate, int maximumBlock, bool patient)
{
    unhurried = patient;
    const bool other = std::abs (sampleRate - fs) > 0.5, otherBlock = block != juce::jmax (1, maximumBlock);
    fs = sampleRate;
    block = juce::jmax (1, maximumBlock);
    mono.assign ((std::size_t) juce::jmax (1, maximumBlock), 0.0f);
    wet.assign (mono.size(), 0.0f);
    for (auto& d : dry)
    {
        const int delay = d.getDelay();
        d.prepare ((int) (kLongest * fs));
        d.setDelay (delay);
    }
    if (other || gathered.empty())
    {
        gathered.assign ((std::size_t) (kGather * fs), 0.0f);
        count = 0;
    }
    const juce::ScopedLock l (guard);
    if (wanted && (other || (otherBlock && wanted->rvc))) // the stream works at the rate of the host, and a short one counts in its blocks
    {
        workingNow = false;
        late = latencyOf (*wanted, state.chunk, state.allowance > 0.0 ? state.allowance : wanted->allowance);
        if (state.allowance > 0.0)
            wanted->allowance = state.allowance;
        if (wanted->rvc && state.chunk > 0)
            wanted->rvc->found = state.chunk;
        ++asked;
        notify();
    }
}

void LiveNatural::want (std::optional<Wish> w)
{
    {
        const juce::ScopedLock l (guard);
        if (w == wanted)
            return;
        wanted = std::move (w);
        ++asked;
        state = {};
        state.what = wanted ? State::Opening : State::Off;
        workingNow = false;
        wantedNow = wanted.has_value();
        if (wanted)
            late = latencyOf (*wanted, 0, wanted->allowance);
    }
    if (! isThreadRunning())
        startThread (juce::Thread::Priority::normal);
    notify();
}

void LiveNatural::meetAgain()
{
    talk->his[0] = 0.0f;
    count = 0;
    const juce::ScopedLock l (guard);
    if (wanted && ! wanted->rvc && wanted->voice == juce::File()) // his own voice is the one that it says everything with
    {
        workingNow = false;
        state = {};
        state.what = State::Opening;
        ++asked;
        notify();
    }
}

LiveNatural::State LiveNatural::getState() const
{
    State s;
    {
        const juce::ScopedLock l (guard);
        s = state;
    }
    if (s.what == State::Listening)
        s.progress = (double) count.load() / juce::jmax (1.0, kGather * fs);
    const juce::SpinLock::ScopedLockType l (swap);
    if (s.what == State::Working && stream != nullptr)
    {
        s.load = stream->load();
        s.missed = stream->missed();
        if (const auto p = stream->problem(); ! p.empty())
        {
            s.what = State::Failed;
            s.problem = p;
        }
    }
    return s;
}

bool LiveNatural::waitUntilSettled (double seconds) const
{
    for (const auto until = juce::Time::getMillisecondCounterHiRes() + 1000.0 * seconds; juce::Time::getMillisecondCounterHiRes() < until; juce::Thread::sleep (5))
    {
        const juce::ScopedLock l (guard);
        const bool heard = state.what == State::Listening && count.load() >= (int) gathered.size(); // it is about to go on
        if (state.what != State::Opening && ! heard)
            return state.what == State::Working;
    }
    return false;
}

void LiveNatural::say (State::What what, double progress, const juce::String& problem)
{
    const juce::ScopedLock l (guard);
    state.what = what;
    state.progress = progress;
    state.problem = problem;
}

void LiveNatural::run()
{
    int done = 0;
    while (! threadShouldExit())
    {
        std::optional<Wish> now;
        int number = 0;
        {
            const juce::ScopedLock l (guard);
            now = wanted;
            number = asked;
        }
        if (number == done)
        {
            wait (-1);
            continue;
        }
        done = number;
        // The old one goes first: two of them do not fit on a small card. The thread of the host has the time to fade it out.
        juce::Thread::sleep (100);
        std::unique_ptr<large::LiveStream> old;
        {
            const juce::SpinLock::ScopedLockType l (swap);
            old = std::move (stream);
        }
        old.reset();
        if (! now)
            continue;
        if (const auto r = open (*now); r.failed())
        {
            const juce::ScopedLock l (guard);
            if (asked == number && ! threadShouldExit()) // otherwise somebody has changed his mind
            {
                state = {};
                state.what = State::Failed;
                state.problem = r.getErrorMessage();
                wantedNow = false; // the light engine goes on, and no later than it is
            }
        }
    }
}

juce::Result LiveNatural::open (const Wish& w)
{
    int number = 0;
    {
        const juce::ScopedLock l (guard);
        number = asked;
    }
    const auto still = [this, number] {
        const juce::ScopedLock l (guard);
        return asked == number && ! threadShouldExit();
    };
    const auto going = [this, &still] (double from, double to) -> large::Progress {
        return [this, &still, from, to] (double p) {
            const bool on = still();
            if (on)
                say (State::Opening, from + (to - from) * p);
            return on;
        };
    };
    const double rate = fs;
    const bool patient = unhurried.load();
    const auto takeOver = [&] (std::unique_ptr<large::Moments> moments, double room, double allowance, int chunk) {
        auto fresh = std::make_unique<large::LiveStream>();
        fresh->start (rate, std::move (moments), room);
        const juce::ScopedLock l (guard);
        if (asked != number || threadShouldExit())
            return juce::Result::fail ("Stopped.");
        const juce::SpinLock::ScopedLockType s (swap);
        for (auto& d : dry)
            d.setDelay (fresh->latency());
        late = fresh->latency();
        stream = std::move (fresh);
        rvcSpeaks = w.rvc.has_value();
        state = {};
        state.what = State::Working;
        state.progress = 1.0;
        state.allowance = patient ? 0.0 : allowance;
        state.chunk = patient ? 0 : chunk;
        workingNow.store (true, std::memory_order_release);
        return juce::Result::ok();
    };
    if (w.rvc)
    {
        std::unique_ptr<large::Moments> moments;
        double allowance = w.allowance;
        int chunk = 0;
        if (const auto r = openRvc (w, still, going, moments, allowance, chunk); r.failed())
            return r;
        return takeOver (std::move (moments), inBlocks (allowance), allowance, chunk);
    }
    std::string error;
    large::NaturalVoice voice;
    {
        large::LargeNets nets (w.nets);
        if (! large::NaturalMoments::isThere (nets, w.mends))
            return juce::Result::fail ("The live engine needs its networks: load them on the FILE page first.");
        if (w.voice != juce::File())
        {
            if (const auto r = naturalVoiceOf (nets, w.voice, voice, going (0.0, 0.3)); r.failed())
                return r;
        }
        else
        {
            if (count.load() < (int) gathered.size())
            {
                say (State::Listening, 0.0);
                gathering = true;
                while (count.load (std::memory_order_acquire) < (int) gathered.size())
                {
                    wait (50);
                    if (! still())
                    {
                        gathering = false;
                        return juce::Result::fail ("Stopped.");
                    }
                }
                gathering = false;
            }
            if (! large::NaturalVoice::make (nets, large::resample (gathered, rate, 44100.0), voice, going (0.0, 0.3), error, true))
                return juce::Result::fail (error);
        }
    }
    auto moments = large::NaturalMoments::open (w.nets, voice, w.size, w.mends, w.ruined, talk, going (0.3, 0.95), error);
    if (moments == nullptr)
        return juce::Result::fail (error);
    // How long the work for one chunk takes here: as a rule, and a third more for a bad moment. If that has not been enough, the next time it is more (roomier).
    const std::vector<float> nothing ((std::size_t) (moments->step() + moments->reach()), 0.0f);
    std::vector<float> out ((std::size_t) moments->step());
    std::array<double, 9> took {};
    for (auto& s : took)
    {
        const auto began = juce::Time::getMillisecondCounterHiRes();
        if (! moments->next (nothing.data(), out.data(), error))
            return juce::Result::fail (error);
        s = 0.001 * (juce::Time::getMillisecondCounterHiRes() - began);
        if (! moments->settle (error))
            return juce::Result::fail (error);
    }
    moments->reset();
    std::sort (took.begin(), took.end());
    const double needed = 1.35 * took[took.size() / 2] + 0.01;
    double allowance = noLessThan (kAllowances, needed);
    const double promised = w.allowance > 0.0 ? w.allowance : kUsually;
    if (patient || (promised >= needed && promised <= 2.0 * allowance)) // the latency that the host has been told is right, or as good
        allowance = promised;
    return takeOver (std::make_unique<Enveloped> (std::move (moments), envelope), allowance, allowance, 0);
}

/** Opens a voice of RVC and finds out how short its chunks may be here: the shortest for which the work takes no more than six tenths of its time, for a card also has to paint the screen (a processor: eight tenths). */
juce::Result LiveNatural::openRvc (const Wish& w, const std::function<bool()>& still, const std::function<large::Progress (double, double)>& going, std::unique_ptr<large::Moments>& out, double& allowance, int& chunk)
{
    const auto& ask = *w.rvc;
    const bool patient = unhurried.load(), open = ask.size.chunk <= 0;
    auto size = ask.size;
    if (open)
        size.chunk = ask.found > 0 ? ask.found : firstChunk (w.nets.card);
    std::string error;
    auto moments = large::RvcMoments::open (w.nets, ask.voice, ask.ear, size, rvcTalk, going (0.0, 0.85), error);
    if (moments == nullptr)
        return juce::Result::fail (error);
    double typical = 0.0;
    for (int round = 0; ! patient; ++round)
    {
        // At the pace of the performance: a card that has nothing to do between two chunks goes to sleep a little, and needs longer.
        const int now = moments->getSize().chunk, times = juce::jlimit (3, 11, 60 / now);
        std::vector<double> took ((std::size_t) times);
        for (auto& t : took)
        {
            if (! still())
                return juce::Result::fail ("Stopped.");
            if (! moments->rehearse (t, error))
                return juce::Result::fail (error);
            juce::Thread::sleep (juce::jmax (0, (int) (10.0 * now - 1000.0 * t)));
        }
        std::nth_element (took.begin(), took.begin() + times / 2, took.end());
        typical = took[(std::size_t) times / 2];
        if (! open || round > 5)
            break;
        const auto fits = [typical] (int c, double share) { return typical <= share * 0.01 * c; };
        const double kShare = shareOf (w.nets.card);
        int next = now;
        if (! fits (now, kShare))
            for (const int c : kRvcChunks)
            {
                next = c;
                if (c > now && fits (c, kShare))
                    break;
            }
        else if (round == 0) // it may have been found when somebody else was at the card
            for (const int c : kRvcChunks)
                if (c < now && fits (c, 0.85 * kShare))
                {
                    next = c;
                    break;
                }
        if (next == now || ! still())
            break;
        if (next > 10 && next > moments->getSize().chunk) // a long chunk would push out the past that it is heard with
        {
            size.chunk = next;
            moments.reset();
            if ((moments = large::RvcMoments::open (w.nets, ask.voice, ask.ear, size, rvcTalk, going (0.85, 0.95), error)) == nullptr)
                return juce::Result::fail (error);
        }
        else if (! moments->setChunk (next, error))
            return juce::Result::fail (error);
    }
    if (! patient)
    {
        const double needed = 1.4 * typical + 0.003;
        if (allowance < needed || allowance > 2.0 * noLessThan (kRvcAllowances, needed))
            allowance = noLessThan (kRvcAllowances, needed);
    }
    else if (allowance <= 0.0)
        allowance = usualAllowance (w.nets.card);
    moments->reset();
    chunk = moments->getSize().chunk;
    out = std::move (moments);
    return juce::Result::ok();
}

void LiveNatural::reset() noexcept
{
    const juce::SpinLock::ScopedTryLockType l (swap);
    if (l.isLocked() && stream != nullptr)
        stream->reset();
}

void LiveNatural::listen (const float* x, int n, bool patient) noexcept
{
    unhurried.store (patient, std::memory_order_relaxed);
    if (! gathering.load (std::memory_order_relaxed))
        return;
    float loud = 0.0f;
    for (int i = 0; i < n; ++i)
        loud = juce::jmax (loud, std::abs (x[i]));
    const int have = count.load (std::memory_order_relaxed), room = juce::jmin (n, (int) gathered.size() - have);
    if (loud > 0.006f && room > 0) // only where he is heard
    {
        std::copy_n (x, room, gathered.begin() + have);
        count.store (have + room, std::memory_order_release);
    }
}

void LiveNatural::process (float* const* io, int channels, int n, const Levels& to, bool patient) noexcept
{
    const juce::SpinLock::ScopedTryLockType l (swap);
    const bool there = l.isLocked() && stream != nullptr && n <= (int) mono.size();
    const float step = (float) (1.0 / (0.02 * fs)); // two hundredths of a second for all of the way
    const auto near = [step] (float& now, float goal) { return now += juce::jlimit (-step, step, goal - now); };
    if (there)
    {
        for (int i = 0; i < n; ++i)
            mono[(std::size_t) i] = near (input, to.input) * (channels > 1 ? 0.5f * (io[0][i] + io[1][i]) : io[0][i]);
        stream->process (mono.data(), wet.data(), n, patient);
        const double seconds = stream->sounding();
        const auto& course = rvcSpeaks ? rvcTalk->course : talk->course;
        shownPitch.store (seconds > 0.0 ? course[(std::size_t) (seconds * (rvcSpeaks ? 100.0 : 44100.0 / 512.0)) % course.size()].load (std::memory_order_relaxed) : 0.0f, std::memory_order_relaxed);
    }
    const float in = input, out = output, share = mix, by = through;
    for (int c = 0; c < channels; ++c)
    {
        dry[(std::size_t) c].process (io[c], io[c], n);
        output = out;
        mix = share;
        through = by;
        for (int i = 0; i < n; ++i)
        {
            const float original = io[c][i], d = in * original, w = there ? wet[(std::size_t) i] : 0.0f;
            const float o = near (output, to.output), m = near (mix, to.mix), b = near (through, to.bypass ? 1.0f : 0.0f);
            const float y = o * (to.source ? d : to.difference ? w - d : there ? d + m * (w - d) : 0.0f); // nothing rather than the original voice: who has chosen another one does not want his own to be heard
            io[c][i] = y + b * (original - y);
        }
    }
}
} // namespace zygote::voices
