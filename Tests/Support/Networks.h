#pragma once

#include "DSP/Identity/VoiceModel.h"
#include "DSP/Neural/ListenerNet.h"
#include "DSP/Neural/MenderNet.h"

#include <cstring>
#include <random>

namespace zygote::test
{
/** Writes network files with random weights in the format of ML/zvista/export.py (without check frames), so that the engine can be
    tested without a trained network. */
class NetworkWriter
{
public:
    explicit NetworkWriter (unsigned seed, bool compact_ = false) : rng (seed), compact (compact_) {}
    void tensor (std::size_t n, double spread, double mean = 0.0)
    {
        std::normal_distribution<double> g (mean, spread);
        lengths.push_back ((std::uint32_t) n);
        rows.push_back (0);
        const auto at = payload.size();
        payload.resize (at + 4 * n);
        for (std::size_t i = 0; i < n; ++i)
        {
            const auto v = (float) g (rng);
            std::memcpy (payload.data() + at + 4 * i, &v, 4);
        }
    }
    void numbers (const std::vector<float>& v)
    {
        lengths.push_back ((std::uint32_t) v.size());
        rows.push_back (0);
        const auto* p = reinterpret_cast<const char*> (v.data());
        payload.insert (payload.end(), p, p + 4 * v.size());
    }
    /** The last tensor again, in steps of one byte. */
    void squeeze (int in, int out)
    {
        const auto n = (std::size_t) (in * out);
        std::vector<float> w (n), steps ((std::size_t) out);
        std::memcpy (w.data(), payload.data() + payload.size() - 4 * n, 4 * n);
        payload.resize (payload.size() - 4 * n);
        std::vector<std::int8_t> bytes ((n + 3) / 4 * 4, 0);
        for (int r = 0; r < out; ++r)
        {
            float top = 1.0e-20f;
            for (int c = 0; c < in; ++c)
                top = std::max (top, std::abs (w[(std::size_t) (r * in + c)]));
            steps[(std::size_t) r] = top / 127.0f;
            for (int c = 0; c < in; ++c)
                bytes[(std::size_t) (r * in + c)] = (std::int8_t) std::lround (w[(std::size_t) (r * in + c)] / steps[(std::size_t) r]);
        }
        const auto put = [this] (const void* p, std::size_t size) { payload.insert (payload.end(), static_cast<const char*> (p), static_cast<const char*> (p) + size); };
        put (steps.data(), 4 * steps.size());
        put (bytes.data(), bytes.size());
        rows.back() = (std::uint32_t) out;
    }
    void dense (int in, int out, double gain = 1.0)
    {
        tensor ((std::size_t) (in * out), gain / std::sqrt ((double) in));
        if (compact && in >= 16 && out >= 16)
            squeeze (in, out);
        tensor ((std::size_t) out, 0.02);
    }
    void block (int d, int k, int steer)
    {
        tensor ((std::size_t) (d * k), 0.4 / std::sqrt ((double) k));
        tensor ((std::size_t) d, 0.0, 1.0);
        dense (d, 3 * d);
        dense (3 * d, d);
        tensor ((std::size_t) d, 0.0, 0.2);
        if (steer > 0)
            dense (steer, 2 * d, 0.1);
    }
    std::vector<char> file (const std::string& json) const
    {
        std::vector<char> b;
        const auto put = [&b] (const void* p, std::size_t n) { b.insert (b.end(), static_cast<const char*> (p), static_cast<const char*> (p) + n); };
        const auto word = [&put] (std::uint32_t v) { put (&v, 4); };
        put (compact ? "ZVN2" : "ZVN1", 4);
        word ((std::uint32_t) json.size());
        put (json.data(), json.size());
        word ((std::uint32_t) lengths.size());
        put (lengths.data(), 4 * lengths.size());
        if (compact)
            put (rows.data(), 4 * rows.size());
        put (payload.data(), payload.size());
        std::uint64_t h = 14695981039346656037ull;
        for (const char c : b)
            h = (h ^ (std::uint8_t) c) * 1099511628211ull;
        put (&h, 8);
        return b;
    }

private:
    std::mt19937 rng;
    bool compact;
    std::vector<std::uint32_t> lengths, rows;
    std::vector<char> payload;
};

/** What stands behind the answers of a test network. taps empty: nothing. transport: this many times the unit matrix. */
struct TestFinish
{
    float transport = 1.0f;
    std::vector<float> taps;           // the same for all cosines
    int amount = 0, reach = 9000;      // of the memory, in thousandths
    bool surface = false;              // a random one
};
inline std::vector<char> coreFile (int d = 48, int m = 24, std::vector<int> ahead = { 1, 0 }, unsigned seed = 1, bool compact = false, const TestFinish& finish = {})
{
    using namespace zygote::voice;
    constexpr int v = 16, id = 24;
    NetworkWriter w (seed, compact);
    w.dense (kContent, d);
    w.dense (kPerformance, 64);
    w.dense (64, d);
    std::string list;
    for (const int a : ahead)
    {
        w.block (d, 7, v);
        list += (list.empty() ? "" : ", ") + std::to_string (a);
    }
    w.tensor ((std::size_t) d, 0.0, 1.0);
    w.dense (d, m);
    w.tensor ((std::size_t) (m * kEnvelope), 0.3);
    w.tensor ((std::size_t) kEnvelope, 3.0, -30.0);
    for (int i = 0; i < 2 * kFinenesses; ++i)
        w.tensor ((std::size_t) m + 1, 0.2, 3.0);
    w.dense (kEnvelope + kPerformance + kContent, id);
    for (int i = 0; i < 3; ++i)
        w.block (id, 5, 0);
    w.dense (id, 4);
    w.dense (8 * id, v);
    if (! finish.taps.empty())
    {
        std::vector<float> t ((std::size_t) (kBands * kBands), 0.0f), h;
        for (int b = 0; b < kBands; ++b)
        {
            t[(std::size_t) (b * (kBands + 1))] = finish.transport;
            h.insert (h.end(), finish.taps.begin(), finish.taps.end());
        }
        w.numbers (t);
        w.numbers (t);
        w.numbers (h);
        w.numbers (h);
        if (finish.surface)
            w.tensor ((std::size_t) ((m + 1) * kSurface), 0.05);
    }
    return w.file ("{\"kind\": \"core\", \"taps\": " + std::to_string (finish.taps.size()) + ", \"memory_amount\": " + std::to_string (finish.amount) + ", \"memory_reach\": " + std::to_string (finish.reach) + (finish.surface ? ", \"surface\": 128" : "") + ", \"width\": " + std::to_string (d) + ", \"features\": " + std::to_string (m) + ", \"voice\": 16, \"identity_width\": 24, \"wide\": 3, \"ahead\": [" + list + "], \"check_frames\": 0}");
}

inline std::vector<char> listenerFile (int d = 48, std::vector<int> ahead = { 1, 1, 0 }, unsigned seed = 2, bool compact = false)
{
    using namespace zygote::voice;
    NetworkWriter w (seed, compact);
    w.dense (ListenerNet::kInput, d);
    std::string list;
    for (const int a : ahead)
    {
        w.block (d, 7, 0);
        list += (list.empty() ? "" : ", ") + std::to_string (a);
    }
    w.tensor ((std::size_t) d, 0.0, 1.0);
    w.dense (d, kContent);
    return w.file ("{\"kind\": \"listener\", \"width\": " + std::to_string (d) + ", \"wide\": 3, \"ahead\": [" + list + "], \"check_frames\": 0}");
}

/** A mender that hears the recording and always answers the same: change (partials, then breath) in dB and ln of the variance. Empty: a random one. */
inline std::vector<char> menderFile (std::vector<float> answer = {}, std::vector<int> ahead = { 1, 0 }, unsigned seed = 5)
{
    using namespace zygote::voice;
    constexpr int d = 48;
    NetworkWriter w (seed);
    w.dense (MenderNet::kInput, d);
    std::string list;
    for (const int a : ahead)
    {
        w.block (d, 7, 0);
        list += (list.empty() ? "" : ", ") + std::to_string (a);
    }
    w.tensor ((std::size_t) d, 0.0, 1.0);
    if (answer.empty())
        w.dense (d, MenderNet::kOutput);
    else
    {
        w.tensor ((std::size_t) (d * MenderNet::kOutput), 0.0);
        w.numbers (answer);
    }
    return w.file ("{\"kind\": \"mender\", \"width\": 48, \"wide\": 3, \"ahead\": [" + list + "], \"check_frames\": 0}");
}
inline std::shared_ptr<const zygote::voice::MenderNet> testMender (std::vector<float> answer = {}, std::vector<int> ahead = { 1, 0 })
{
    std::string e;
    const auto f = menderFile (std::move (answer), std::move (ahead));
    return zygote::voice::MenderNet::read (f.data(), f.size(), e);
}

inline std::shared_ptr<const zygote::voice::CoreNet> randomCore (std::vector<int> ahead = { 1, 0 }, unsigned seed = 1)
{
    std::string e;
    const auto f = coreFile (48, 24, std::move (ahead), seed, false, { 1.2f, { 1.4f, -0.3f, -0.1f }, 1000, 9000 });
    return zygote::voice::CoreNet::read (f.data(), f.size(), e);
}
inline std::shared_ptr<const zygote::voice::ListenerNet> randomListener (std::vector<int> ahead = { 1, 1, 0 }, unsigned seed = 2)
{
    std::string e;
    const auto f = listenerFile (48, std::move (ahead), seed);
    return zygote::voice::ListenerNet::read (f.data(), f.size(), e);
}

/** A sung vowel sequence with breath and pauses. */
inline std::vector<float> singer (double fs, double seconds, double pitch, unsigned seed = 1, double size = 1.0)
{
    const int n = (int) (fs * seconds);
    std::vector<float> x ((std::size_t) n, 0.0f);
    std::mt19937 rng (seed);
    std::normal_distribution<double> g (0.0, 1.0);
    double phase = 0.0, noise = 0.0;
    const double vowels[4][3] = { { 730, 1090, 2440 }, { 270, 2290, 3010 }, { 570, 840, 2410 }, { 530, 1840, 2480 } };
    for (int i = 0; i < n; ++i)
    {
        const double t = i / fs, beat = std::fmod (t, 0.5);
        const int note = (int) (t / 0.5);
        const double f = pitch * std::exp2 (((note * 5) % 12) / 24.0 + 0.03 * std::sin (6.28318530718 * 5.5 * t));
        phase += f / fs;
        const double on = beat < 0.06 ? beat / 0.06 : (beat > 0.4 ? std::max (0.0, 1.0 - (beat - 0.4) / 0.04) : 1.0);
        double s = 0.0;
        if (on > 0.0)
            for (int h = 1; h * f < 0.4 * fs && h * f < 12000.0; ++h)
            {
                double a = 0.0;
                for (int k = 0; k < 3; ++k)
                {
                    const double d = (h * f - size * vowels[note % 4][k]) / (60.0 + 40.0 * k);
                    a += 1.0 / (1.0 + d * d);
                }
                s += (a + 0.01) / std::sqrt ((double) h) * std::cos (6.28318530718 * h * phase + 0.3 * h);
            }
        noise = 0.6 * noise + 0.4 * g (rng);
        x[(std::size_t) i] = (float) (0.12 * on * s + (beat > 0.42 && beat < 0.49 ? 0.03 : 0.002) * noise);
    }
    return x;
}
} // namespace zygote::test
