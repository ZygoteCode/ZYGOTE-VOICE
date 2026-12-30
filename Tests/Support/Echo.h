#pragma once

#include "Support/TinyWeights.h"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace zygote::test
{
/** Stand-ins for the networks of the natural engine at work live, in a folder as the plug-in installs the real ones (ML/tools/make_tiny_weights.py, echo): what comes out is as loud as what went in. quick: with
    the ear that hears a moment at a time. */
inline void installEcho (const std::filesystem::path& folder, bool quick = true)
{
    std::filesystem::create_directories (folder);
    const auto write = [&folder] (const std::string& name, const auto& bytes) { std::ofstream (folder / name, std::ios::binary).write (reinterpret_cast<const char*> (bytes.data()), (std::streamsize) bytes.size()); };
    const auto put = [&write] (const std::string& name, const auto& graph) {
        for (const char* e : { ".weights", ".txt", ".check" })
            write (name + e, std::vector<char> (4, 0));
        write (name + ".onnx", graph);
    };
    put ("whisper", tiny::echoEar);
    put ("restorer_ear", tiny::echoEar);
    put ("restorer_told", tiny::echoTold);
    put ("guide", tiny::echoGuide);
    put ("restorer_guide", tiny::echoGuide);
    put ("rmvpe", tiny::echoPitch);
    put ("campplus", tiny::echoWho);
    put ("bigvgan", tiny::echoSound);
    put ("live", tiny::echoLive);
    write ("live.24.12.onnx", tiny::echoLiveLong);
    write ("live.12.8.onnx", tiny::echoLiveShort);
    if (quick)
        for (const std::string name : { "quick", "quick_restorer" })
        {
            put (name, tiny::echoQuick);
            write (name + ".11.onnx", tiny::echoQuickShort);
        }
    put ("live_restorer", tiny::echoMend);
    write ("live_restorer.24.12.onnx", tiny::echoMendLong);
    write ("live_restorer.12.8.onnx", tiny::echoMendShort);
}

/** Stand-ins for a voice of RVC and all that it hears with (ML/tools/make_tiny_weights.py, rvc): it hums at 180 Hz, or what it is moved to, as loud as what went in. The voice lies in the folder `voice` of the others, as the
    plug-in lays one down. */
inline std::filesystem::path installRvcEcho (const std::filesystem::path& folder, const std::string& name = "Echo")
{
    const auto voice = folder / "RVC" / name;
    std::filesystem::create_directories (voice);
    const auto write = [] (const std::filesystem::path& file, const auto& bytes) { std::ofstream (file, std::ios::binary).write (reinterpret_cast<const char*> (bytes.data()), (std::streamsize) (bytes.size() * sizeof (bytes[0]))); };
    const std::vector<char> nothing (4, 0);
    const std::string about = "zygote voice 1\nversion\t2\nmake\thifi\nstages\t48\nspeakers\t2\nlast layer\t0\nembedder\tcontentvec\nabout\t7 epochs\n", said = "{\"name\": \"" + name + "\", \"confirmed\": true}";
    for (const auto& [as, graph] : { std::pair { "contentvec", &tiny::rvcEar }, std::pair { "contentvec_old", &tiny::rvcEar }, std::pair { "fcpe", &tiny::rvcFcpe }, std::pair { "rmvpe", &tiny::echoPitch } })
    {
        for (const char* e : { ".weights", ".txt", ".check" })
            write (folder / (std::string (as) + e), nothing);
        write (folder / (std::string (as) + ".onnx"), *graph);
    }
    write (voice / "words.onnx", tiny::rvcWords);
    write (voice / "sound.onnx", tiny::rvcSound);
    write (voice / "words.weights", nothing);
    write (voice / "sound.weights", nothing);
    write (voice / "who.bin", std::vector<float> (512, 0.0f));
    write (voice / "kind.txt", about);
    write (voice / "voice.json", said);
    return voice;
}

/** Noise that somebody switches on and off at odd times; bright: more highs than lows, which the stand-in takes for a voice an octave higher. */
inline std::vector<float> bursts (double rate, double seconds, bool bright, unsigned seed = 1)
{
    std::mt19937 dice (seed);
    std::normal_distribution<float> normal;
    std::uniform_real_distribution<double> length (0.12, 0.5);
    std::vector<float> x ((std::size_t) (rate * seconds));
    double until = 0.0, before = 0.0, soft = 0.0;
    bool on = false;
    const double slow = 1.0 - std::exp (-6.283185307179586 * 700.0 / rate);
    for (std::size_t i = 0; i < x.size(); ++i)
    {
        const double t = (double) i / rate;
        if (t >= until)
        {
            on = ! on;
            until = t + length (dice);
        }
        const double v = normal (dice);
        soft += slow * (v - soft);
        x[i] = (float) ((on ? 1.0 : 0.0) * (bright ? 0.15 * (v - before) : 0.8 * soft));
        before = v;
    }
    return x;
}

/** By how many seconds y comes later than x, told from how loud both are, 5 ms at a time; at most half a second. */
inline double laterBy (const std::vector<float>& x, const std::vector<float>& y, double rate, double from)
{
    const auto level = [rate] (const std::vector<float>& v) {
        const auto hop = (std::size_t) (0.005 * rate);
        std::vector<double> l;
        for (std::size_t i = 0; i + hop <= v.size(); i += hop)
        {
            double e = 0.0;
            for (std::size_t k = i; k < i + hop; ++k)
                e += (double) v[k] * v[k];
            l.push_back (std::max (-60.0, 10.0 * std::log10 (e / (double) hop + 1.0e-12)));
        }
        return l;
    };
    const auto a = level (x), b = level (y);
    const int first = (int) (from / 0.005), n = (int) std::min (a.size(), b.size());
    double best = -1.0e300;
    int at = 0;
    for (int lag = -100; lag <= 100; ++lag)
    {
        double sa = 0.0, sb = 0.0, ab = 0.0, aa = 0.0, bb = 0.0, count = 0.0;
        for (int t = std::max (first, first - lag); t < n && t + lag < n; ++t)
        {
            if (t + lag < 0)
                continue;
            const double p = a[(std::size_t) t], q = b[(std::size_t) (t + lag)];
            sa += p;
            sb += q;
            ab += p * q;
            aa += p * p;
            bb += q * q;
            count += 1.0;
        }
        const double r = (ab - sa * sb / count) / std::sqrt ((aa - sa * sa / count) * (bb - sb * sb / count) + 1.0e-9);
        if (r > best)
        {
            best = r;
            at = lag;
        }
    }
    return best > 0.5 ? 0.005 * at : 1.0e9; // not alike at all
}
} // namespace zygote::test
