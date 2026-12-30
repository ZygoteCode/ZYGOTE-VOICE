#include "Large/LiveStream.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <numbers>

namespace zygote::large
{
namespace
{
constexpr int kSteps = 512, kCrossings = 32; // of the table of the filter; zero crossings on each side
constexpr double kBeta = 9.0;

double bessel (double x)
{
    double sum = 1.0, term = 1.0;
    for (int k = 1; k < 40 && term > 1.0e-12 * sum; ++k)
    {
        term *= (0.5 * x / k) * (0.5 * x / k);
        sum += term;
    }
    return sum;
}
} // namespace

void Resampler::prepare (double from, double to)
{
    ratio = from / to;
    const bool same = std::abs (from - to) < 1.0e-9;
    cut = 0.95 * std::min (1.0, to / from);
    half = same ? 0.0 : kCrossings / cut;
    table.assign ((std::size_t) (kCrossings * kSteps + 2), 0.0f);
    for (int i = 0; i <= kCrossings * kSteps; ++i)
    {
        const double v = (double) i / kSteps, u = v / kCrossings;
        table[(std::size_t) i] = (float) (cut * (i == 0 ? 1.0 : std::sin (std::numbers::pi * v) / (std::numbers::pi * v)) * bessel (kBeta * std::sqrt (std::max (0.0, 1.0 - u * u))) / bessel (kBeta));
    }
    reset();
}

void Resampler::reset()
{
    // Before the first sample there was silence.
    held.assign ((std::size_t) std::ceil (half) + 1, 0.0f);
    first = -(std::int64_t) held.size();
    next = 0;
}

void Resampler::add (const float* x, std::size_t n, std::vector<float>& out)
{
    if (half == 0.0)
    {
        out.insert (out.end(), x, x + n);
        return;
    }
    held.insert (held.end(), x, x + n);
    const auto end = first + (std::int64_t) held.size();
    for (;; ++next)
    {
        const double at = (double) next * ratio;
        const auto a = (std::int64_t) std::ceil (at - half), b = (std::int64_t) std::floor (at + half);
        if (b >= end)
            break;
        double sum = 0.0;
        for (auto i = a; i <= b; ++i)
        {
            const double p = std::abs ((double) i - at) * cut * kSteps;
            const auto k = (std::size_t) p;
            if (k < (std::size_t) (kCrossings * kSteps))
                sum += held[(std::size_t) (i - first)] * (table[k] + (p - (double) k) * (table[k + 1] - table[k]));
        }
        out.push_back ((float) sum);
    }
    // What nobody needs any more goes, not every time.
    const auto needless = (std::int64_t) std::ceil ((double) next * ratio - half) - first - 1;
    if (needless > 8192)
    {
        held.erase (held.begin(), held.begin() + (std::ptrdiff_t) needless);
        first += needless;
    }
}

int LiveStream::latencyFor (double hostRate, double rate, int step, int reach, double allowance, double heardRate)
{
    Resampler in, out;
    in.prepare (hostRate, heardRate > 0.0 ? heardRate : rate);
    out.prepare (rate, hostRate);
    return (int) std::ceil ((step + reach + out.reach()) * (hostRate / rate) + in.reach()) + 2 + (int) std::ceil (allowance * hostRate);
}

void LiveStream::start (double hostRate, std::unique_ptr<Moments> m, double allowance)
{
    stop();
    fs = hostRate;
    model = std::move (m);
    slack = (int) std::ceil (allowance * fs);
    late = latencyFor (fs, model->rate(), model->step(), model->reach(), allowance, model->heardRate());
    std::int64_t size = 1;
    while (size < (std::int64_t) (4 * late) + (std::int64_t) (2.0 * fs))
        size *= 2;
    given.assign ((std::size_t) size, 0.0f);
    made.assign ((std::size_t) size, 0.0f);
    mask = size - 1;
    written = ready = anew = lost = 0;
    shownLoad = 0.0;
    gain = last = 0.0f;
    ending = failed = false;
    {
        const std::lock_guard lock (guard);
        trouble.clear();
    }
    worker = std::thread ([this] { work(); });
}

void LiveStream::stop()
{
    ending = true;
    bell.fetch_add (1, std::memory_order_release);
    bell.notify_all();
    if (worker.joinable())
        worker.join();
}

std::string LiveStream::problem() const
{
    const std::lock_guard lock (guard);
    return trouble;
}

void LiveStream::reset() noexcept
{
    anew.store (written.load (std::memory_order_relaxed), std::memory_order_release);
    bell.fetch_add (1, std::memory_order_release);
    bell.notify_one();
}

void LiveStream::process (const float* in, float* out, int n, bool patient) noexcept
{
    const auto at = written.load (std::memory_order_relaxed);
    // Never more at once than the rings hold.
    const int most = (int) std::min<std::int64_t> (mask + 1 - 2 * (std::int64_t) late, 1 << 16);
    if (n > most)
    {
        process (in, out, most, patient);
        process (in + most, out + most, n - most, patient);
        return;
    }
    waiting.store (patient, std::memory_order_relaxed);
    for (int i = 0; i < n; ++i)
        given[(std::size_t) ((at + i) & mask)] = in[i];
    written.store (at + n, std::memory_order_release);
    bell.fetch_add (1, std::memory_order_release);
    bell.notify_one(); // wakes the other thread at once, where a short sleep of its own may last fifteen milliseconds on Windows
    const auto from = at - late, begun = std::max<std::int64_t> (0, anew.load (std::memory_order_acquire));
    if (patient && from + n > begun)
        while (ready.load (std::memory_order_acquire) < from + n && ! failed.load (std::memory_order_acquire) && worker.joinable())
            std::this_thread::sleep_for (std::chrono::microseconds (200));
    const auto have = ready.load (std::memory_order_acquire);
    const float slope = (float) (1.0 / (0.005 * fs)); // five milliseconds
    std::int64_t missing = 0;
    for (int i = 0; i < n; ++i)
    {
        const auto t = from + i;
        const bool there = t >= begun && t < have;
        missing += t >= begun && ! there ? 1 : 0;
        if (there)
        {
            gain = std::min (1.0f, gain + slope);
            last = made[(std::size_t) (t & mask)];
            out[i] = gain * last;
        }
        else
        {
            gain = std::max (0.0f, gain - slope); // the last sample dies away
            out[i] = gain * last;
        }
    }
    if (missing > 0)
        lost.fetch_add (missing, std::memory_order_relaxed);
}

void LiveStream::work()
{
    using Clock = std::chrono::steady_clock;
    Resampler in, out;
    in.prepare (fs, model->heardRate());
    out.prepare (model->rate(), fs);
    const auto step = (std::size_t) model->step(), taking = (std::size_t) model->heardSamples (model->step()), all = taking + (std::size_t) model->heardSamples (model->reach());
    std::vector<float> piece, heard, said (step), result;
    std::int64_t taken = 0, begun = 0, put = 0; // samples of the host that have been taken; where the sound begins; samples that have been made
    double mean = 0.0;
    std::string error;
    const auto stepOfHost = (std::int64_t) std::ceil ((double) step * fs / model->rate());
    const auto begin = [&] (std::int64_t from) {
        in.reset();
        out.reset();
        model->reset();
        heard.clear();
        for (auto t = std::max (put, from - mask); t < from; ++t) // what is left out is silence, not what lay there before
            made[(std::size_t) (t & mask)] = 0.0f;
        begun = taken = put = from;
        ready.store (put, std::memory_order_release);
    };
    begin (0);
    while (! ending.load (std::memory_order_relaxed))
    {
        const auto rung = bell.load (std::memory_order_acquire);
        const auto end = written.load (std::memory_order_acquire), fresh = anew.load (std::memory_order_acquire);
        // So far behind that whatever comes next comes too late: it begins again with what is said now. Not while the host waits for it: then nothing is ever too late.
        const bool hopeless = ! waiting.load (std::memory_order_relaxed) && end - put > late + stepOfHost;
        if (fresh > begun || hopeless)
        {
            const auto from = hopeless ? std::max (fresh, end - late / 2) : fresh;
            if (hopeless)
                lost.fetch_add (std::max<std::int64_t> (0, from - std::max (put, end - late)), std::memory_order_relaxed);
            begin (from);
            continue;
        }
        if (end > taken)
        {
            piece.resize ((std::size_t) (end - taken));
            for (std::size_t i = 0; i < piece.size(); ++i)
                piece[i] = given[(std::size_t) ((taken + (std::int64_t) i) & mask)];
            taken = end;
            in.add (piece.data(), piece.size(), heard);
        }
        if (heard.size() < all)
        {
            if (! ending.load (std::memory_order_relaxed))
                bell.wait (rung, std::memory_order_acquire);
            continue;
        }
        const auto stopped = [&] {
            {
                const std::lock_guard lock (guard);
                trouble = error.empty() ? "The networks have stopped." : error;
            }
            failed.store (true, std::memory_order_release);
        };
        const auto t = Clock::now();
        if (! model->next (heard.data(), said.data(), error))
            return stopped();
        heard.erase (heard.begin(), heard.begin() + (std::ptrdiff_t) taking);
        result.clear();
        out.add (said.data(), step, result);
        for (const float v : result)
            made[(std::size_t) (put++ & mask)] = std::isfinite (v) ? v : 0.0f;
        ready.store (put, std::memory_order_release);
        if (! model->settle (error))
            return stopped();
        const double cost = std::chrono::duration<double> (Clock::now() - t).count() * model->rate() / (double) step;
        mean = mean == 0.0 ? cost : mean + 0.1 * (cost - mean);
        shownLoad.store (mean, std::memory_order_relaxed);
    }
}
} // namespace zygote::large
