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

int latencyOf (double fs, const large::NaturalMoments::Size& size, double allowance)
{
    return large::LiveStream::latencyFor (fs, 44100.0, size.chunk * 512, size.ahead * 512, allowance);
}
} // namespace

double LiveNatural::roomier (double allowance) noexcept
{
    for (const double a : kAllowances)
        if (a > allowance + 1.0e-6)
            return a;
    return kAllowances.back();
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
        case Param::Expression: return true;
        default: return false;
    }
}

bool LiveNatural::usesForFiles (voice::Param p) noexcept
{
    using voice::Param;
    return uses (p) || p == Param::Similarity || p == Param::Emotion || p == Param::Breath || p == Param::Restore;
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
    return voice == o.voice && mends == o.mends && ruined == o.ruined && size.chunk == o.size.chunk && size.ahead == o.size.ahead && nets.library == o.nets.library && nets.folder == o.nets.folder && nets.card == o.nets.card;
}

void LiveNatural::prepare (double sampleRate, int maximumBlock, bool patient)
{
    unhurried = patient;
    const bool other = std::abs (sampleRate - fs) > 0.5;
    fs = sampleRate;
    mono.assign ((std::size_t) juce::jmax (1, maximumBlock), 0.0f);
    wet.assign (mono.size(), 0.0f);
    for (auto& d : dry)
    {
        const int delay = d.getDelay();
        d.prepare ((int) (4.0 * fs));
        d.setDelay (delay);
    }
    if (other || gathered.empty())
    {
        gathered.assign ((std::size_t) (kGather * fs), 0.0f);
        count = 0;
    }
    const juce::ScopedLock l (guard);
    if (other && wanted) // the stream works at the rate of the host
    {
        workingNow = false;
        late = latencyOf (fs, wanted->size, state.allowance > 0.0 ? state.allowance : wanted->allowance > 0.0 ? wanted->allowance : kUsually);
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
            late = latencyOf (fs, wanted->size, wanted->allowance > 0.0 ? wanted->allowance : kUsually);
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
    if (wanted && wanted->voice == juce::File()) // his own voice is the one that it says everything with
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
    const auto going = [this, &still] (double from, double to) {
        return [this, &still, from, to] (double p) {
            const bool on = still();
            if (on)
                say (State::Opening, from + (to - from) * p);
            return on;
        };
    };
    const double rate = fs;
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
    double allowance = kAllowances.back();
    for (std::size_t i = kAllowances.size(); i-- > 0;)
        if (needed <= kAllowances[i])
            allowance = kAllowances[i];
    const double promised = w.allowance > 0.0 ? w.allowance : kUsually;
    const bool patient = unhurried.load();
    if (patient || (promised >= needed && promised <= 2.0 * allowance)) // the latency that the host has been told is right, or as good
        allowance = promised;
    auto fresh = std::make_unique<large::LiveStream>();
    fresh->start (rate, std::move (moments), allowance);
    {
        const juce::ScopedLock l (guard);
        if (asked != number || threadShouldExit())
            return juce::Result::fail ("Stopped.");
        const juce::SpinLock::ScopedLockType s (swap);
        for (auto& d : dry)
            d.setDelay (fresh->latency());
        late = fresh->latency();
        stream = std::move (fresh);
        state = {};
        state.what = State::Working;
        state.progress = 1.0;
        state.allowance = patient ? 0.0 : allowance;
        workingNow.store (true, std::memory_order_release);
    }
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
        const double row = stream->sounding() * 44100.0 / 512.0;
        shownPitch.store (row > 0.0 ? talk->course[(std::size_t) row % talk->course.size()].load (std::memory_order_relaxed) : 0.0f, std::memory_order_relaxed);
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
