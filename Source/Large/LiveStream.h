#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace zygote::large
{
/** Something that says a voice anew a moment at a time: networks on a card or on the processor. One thread at a time. */
class Moments
{
public:
    virtual ~Moments() = default;
    [[nodiscard]] virtual double rate() const = 0; // of the sound that it is given and gives
    [[nodiscard]] virtual int step() const = 0;    // samples that it gives at once
    [[nodiscard]] virtual int reach() const = 0;   // samples after these that it has to have heard
    /** Of the sound that it is given, where that is another one; step() and reach() are then as long in time, and whole numbers of samples. */
    [[nodiscard]] virtual double heardRate() const { return rate(); }
    [[nodiscard]] int heardSamples (int samples) const { return (int) (samples * heardRate() / rate() + 0.5); }
    /** heard: step() + reach() samples (at heardRate()), the first one belongs to the first that it gives. said: step() samples. False with a message: it cannot go on. */
    virtual bool next (const float* heard, float* said, std::string& error) = 0;
    /** What is left to do for the step that next() has just given, and can wait until its sound is on its way. */
    virtual bool settle (std::string&) { return true; }
    /** What comes now has nothing to do with what was. */
    virtual void reset() = 0;
};

/** Another sampling rate for a sound that never ends: windowed sines, as resample() in Signal.h. Sample 0 stays sample 0. */
class Resampler
{
public:
    void prepare (double from, double to);
    void reset();
    /** Takes n samples and appends all that can be worked out now. */
    void add (const float* x, std::size_t n, std::vector<float>& out);
    /** So many samples of the input after a moment have to be there before this moment comes out. */
    [[nodiscard]] double reach() const noexcept { return half; }

private:
    double ratio = 1.0, cut = 1.0, half = 0.0; // input samples for one of the output; share of the band; half the length of the filter in input samples
    std::vector<float> table, held;
    std::int64_t first = 0, next = 0; // number of the first sample in `held`, and of the next one that comes out
};

/** Carries sound between the thread of the host, which must never wait, and a thread of its own on which Moments work, and says how late all of it is. The host's thread only copies. What comes too late is
    left out: silence, never the original voice. */
class LiveStream
{
public:
    LiveStream() = default;
    ~LiveStream() { stop(); }
    LiveStream (const LiveStream&) = delete;
    LiveStream& operator= (const LiveStream&) = delete;

    /** Not while process() runs. allowance: seconds that the work for one step may take; the longer, the later everything comes and the safer it is. */
    void start (double hostRate, std::unique_ptr<Moments> model, double allowance);
    void stop();
    [[nodiscard]] bool isRunning() const noexcept { return worker.joinable(); }

    /** Samples of the host between what goes in and what comes out. */
    [[nodiscard]] int latency() const noexcept { return late; }
    /** What it will be, for a model with this rate, step and reach. heardRate: 0, the same. */
    [[nodiscard]] static int latencyFor (double hostRate, double rate, int step, int reach, double allowance, double heardRate = 0.0);
    /** Thread of the host. In place or not. patient: the host renders without a clock, so waiting is right. */
    void process (const float* in, float* out, int n, bool patient = false) noexcept;
    /** What comes from now on has nothing to do with what was: silence until it has gone through. Any thread, not at the same time as process(). */
    void reset() noexcept;

    /** Seconds of work for a second of sound, the mean of the last ones; 1 and more: the computer does not keep up. */
    [[nodiscard]] double load() const noexcept { return shownLoad.load (std::memory_order_relaxed); }
    /** Seconds from the beginning of the sound to what comes out now; below 0: nothing yet. */
    [[nodiscard]] double sounding() const noexcept { return (double) (written.load (std::memory_order_relaxed) - late - anew.load (std::memory_order_relaxed)) / fs; }
    /** Samples that came too late since start(). */
    [[nodiscard]] std::int64_t missed() const noexcept { return lost.load (std::memory_order_relaxed); }
    /** Why nothing comes any more; empty: all is well. Not for the thread of the host. */
    [[nodiscard]] std::string problem() const;

private:
    void work();
    std::unique_ptr<Moments> model;
    std::thread worker;
    std::atomic<bool> ending { false }, failed { false };
    mutable std::mutex guard;
    std::string trouble;

    double fs = 48000.0;
    int late = 0, slack = 0;                  // latency; the part of it that is there for the work
    std::vector<float> given, made;           // rings, by the number of the sample
    std::int64_t mask = 0;
    std::atomic<std::int64_t> written { 0 };  // samples of the host so far
    std::atomic<std::uint32_t> bell { 0 };    // rung whenever there may be something to do
    std::atomic<std::int64_t> ready { 0 };    // samples that have been made so far
    std::atomic<std::int64_t> anew { 0 };     // the sound begins anew at this sample
    std::atomic<std::int64_t> lost { 0 };
    std::atomic<bool> waiting { false };      // the host renders without a clock
    std::atomic<double> shownLoad { 0.0 };
    float gain = 0.0f, last = 0.0f;           // of the thread of the host: nothing may click
};
} // namespace zygote::large
