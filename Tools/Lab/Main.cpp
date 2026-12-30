// zvoice_lab: what the plug-in does, from the command line. The training lab prepares its data with it, so a network learns
// exactly what it will hear later.
//
//   zvoice_lab analyse <list.txt> [threads]     every line: in.wav|out.npy|lowest Hz|highest Hz
//       out.npy: frames x (5 + 3 * bands): f0, slope (oct/s), curve (oct/s^2), voicing, loudness (dB), harmonic (dB), noise (dB per hertz),
//                plain spectrum (dB per hertz)
//   zvoice_lab convert <in.wav> <out.wav> [--semitones s] [--targets t.f32] [--texture 0..1] [--low Hz] [--high Hz]
//   zvoice_lab clone <core.zvn> <jobs.txt> [threads]
//       every line: source.wav|source.content|out.wav|semitones, "match" or "octave"|ref1.wav;ref1.content[;ref2.wav;...]|low Hz|high Hz[|answers.f32[|said.f32]]
//       .content: 32-bit floats, 256 per frame (what the listener network or its teacher heard)
//   zvoice_lab listen <listener.zvn> <in.wav> <out.f32> [low Hz] [high Hz]     content vectors, 256 per frame
//       t.f32: 32-bit floats, one row per frame: pitch ratio, 80 harmonic and 80 noise levels in dB. Without it only the pitch moves.
//   zvoice_lab perform <folder with listener_*.zvn and core_*.zvn> <jobs.txt> [threads]     the engine of the plug-in itself
//       every line: source.wav|out.wav|ref1.wav[;ref2.wav;...]|low Hz|high Hz|quality=0;similarity=100;...
//       ... <jobs.txt> <threads> <folder of the big networks> <card or -1> [seconds]   the engine for files: every sound made anew
//       without a reference the voice stays the source's: restoration alone (restoreOn=1, with mender_*.zvn in the folder)
//   zvoice_lab mend <mender.zvn> <in.wav> <out.f32> [low Hz] [high Hz] [amount] [lost] [enhance]     480 numbers per frame: what the network says
//       (correction and ln of the variance, 160 each), and the restored envelopes (160)
//   zvoice_lab surface <jobs.txt> [threads]     every line: in.wav|out.f32|low Hz|high Hz: what a spectrogram shows beyond the envelopes, 128 a frame
//   zvoice_lab latency <folder>                 what the engine reports for every quality and rate
//   zvoice_lab cost <folder> <voice.wav>        processor time of every quality, one short run
//   zvoice_lab tensors <file>                   what a file of published weights holds: name|shape|CRC-32 of its numbers as floats
//   zvoice_lab install <folder with .onnx, .txt, .check> <name> <official file> <where to>     lays the numbers of an official file down
//   zvoice_lab graph <folder> <name> [card or -1] [threads] [file with a larger input: name.f32, its last size]     check and speed
//   zvoice_lab large <folder> <in.wav> <out> [card or -1]     the big networks on a recording: <out>.content (256 a frame), <out>.pitch (Hz and
//       certainty every 10 ms), <out>.mel (128 a frame), <out>.wav (the recording through BigVGAN)
//   zvoice_lab natural <performance.wav> <voice.wav> <out.wav> <folder of the big networks> [card] [name=value ..]
//   zvoice_lab rvc add | file | live | pitch | clean | gate | index ..     voices of RVC and Applio, see rvcVoice()
//   zvoice_lab cards                            graphics cards as the engine for files sees them
#include "DSP/Analysis/VoiceTrack.h"
#include "DSP/Engine/Conversion.h"
#include "DSP/Engine/VoiceEngine.h"
#include "DSP/Neural/ListenerNet.h"
#include "Large/LargeEngine.h"
#include "Large/Natural.h"
#include "Large/NaturalLive.h"
#include "Large/Scribe.h"
#include "Large/Recipe.h"
#include "Large/Rvc/Cleanup.h"
#include "Large/Rvc/Rvc.h"
#include "Large/Rvc/RvcLive.h"
#include "Large/Surface.h"
#include "RenderTool/WavFile.h"
#include "Weights/TensorFile.h"

#include <map>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <ranges>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace zygote;

namespace
{
std::vector<std::string> split (const std::string& s, char at)
{
    std::vector<std::string> out { "" };
    for (const char c : s)
        if (c == at)
            out.emplace_back();
        else if (c != '\r')
            out.back() += c;
    return out;
}

bool readMono (const std::string& path, std::vector<float>& x, double& rate, std::string& error)
{
    tools::AudioData a;
    if (! tools::readWav (path, a, error))
        return false;
    rate = a.sampleRate;
    x.assign ((std::size_t) a.numSamples(), 0.0f);
    for (const auto& c : a.channels)
        for (std::size_t i = 0; i < x.size(); ++i)
            x[i] += c[i] / (float) a.numChannels();
    return true;
}

int analyse (int argc, char** argv)
{
    if (argc < 3)
        return 2;
    std::ifstream list (argv[2]);
    std::vector<std::string> jobs;
    for (std::string line; std::getline (list, line);)
        if (! line.empty())
            jobs.push_back (line);
    const int threads = argc > 3 ? std::max (1, std::atoi (argv[3])) : 1;
    std::atomic<int> next { 0 }, failed { 0 };
    std::mutex say;
    const auto work = [&] {
        for (int j = next++; j < (int) jobs.size(); j = next++)
        {
            const auto f = split (jobs[(std::size_t) j], '|');
            std::string error;
            std::vector<float> x;
            double rate = 0.0;
            bool ok = f.size() >= 2 && readMono (f[0], x, rate, error);
            if (ok)
            {
                voice::TrackSettings s;
                if (f.size() >= 4)
                {
                    s.lowestHz = std::atof (f[2].c_str());
                    s.highestHz = std::atof (f[3].c_str());
                }
                voice::Track t;
                voice::analyseRecording (x.data(), (int) x.size(), rate, s, t);
                const int cols = 5 + 3 * voice::kBands;
                std::vector<float> table;
                table.reserve ((std::size_t) (t.frames() * cols));
                for (int i = 0; i < t.frames(); ++i)
                {
                    const auto k = (std::size_t) i;
                    for (const float v : { t.f0[k], t.slope[k], t.curve[k], t.voicing[k], t.loudness[k] })
                        table.push_back (v);
                    table.insert (table.end(), t.envelope[k].harmonic.begin(), t.envelope[k].harmonic.end());
                    table.insert (table.end(), t.envelope[k].noise.begin(), t.envelope[k].noise.end());
                    table.insert (table.end(), t.plain[k].begin(), t.plain[k].end());
                }
                ok = tools::writeNpyFloat32 (f[1], table, t.frames(), cols, error);
            }
            if (! ok)
            {
                ++failed;
                const std::scoped_lock guard (say);
                std::fprintf (stderr, "failed: %s (%s)\n", jobs[(std::size_t) j].c_str(), error.c_str());
            }
        }
    };
    std::vector<std::thread> pool;
    for (int i = 0; i < threads; ++i)
        pool.emplace_back (work);
    for (auto& t : pool)
        t.join();
    std::printf ("%d recordings, %d failed\n", (int) jobs.size(), failed.load());
    return failed == 0 ? 0 : 1;
}
int convert (int argc, char** argv)
{
    if (argc < 4)
        return 2;
    double semitones = 0.0, texture = 1.0;
    voice::TrackSettings settings;
    std::string targetFile, error;
    for (int i = 4; i + 1 < argc; i += 2)
    {
        const std::string key = argv[i];
        if (key == "--semitones")
            semitones = std::atof (argv[i + 1]);
        else if (key == "--targets")
            targetFile = argv[i + 1];
        else if (key == "--texture")
            texture = std::atof (argv[i + 1]);
        else if (key == "--low")
            settings.lowestHz = std::atof (argv[i + 1]);
        else if (key == "--high")
            settings.highestHz = std::atof (argv[i + 1]);
        else
            return 2;
    }
    std::vector<float> x, y;
    double rate = 0.0;
    if (! readMono (argv[2], x, rate, error))
    {
        std::fprintf (stderr, "%s\n", error.c_str());
        return 1;
    }
    voice::Track track;
    voice::analyseRecording (x.data(), (int) x.size(), rate, settings, track);
    std::vector<float> table;
    if (! targetFile.empty())
    {
        std::ifstream f (targetFile, std::ios::binary);
        for (float v; f.read (reinterpret_cast<char*> (&v), sizeof (v));)
            table.push_back (v);
        if (table.size() < (std::size_t) (track.frames() * (1 + 2 * voice::kBands)))
        {
            std::fprintf (stderr, "%d rows expected\n", track.frames());
            return 1;
        }
    }
    std::vector<voice::TargetFrame> targets ((std::size_t) track.frames());
    for (std::size_t t = 0; t < targets.size(); ++t)
    {
        double ratio = std::exp2 (semitones / 12.0);
        targets[t].envelope = track.envelope[t];
        if (! table.empty())
        {
            const float* row = table.data() + t * (1 + 2 * voice::kBands);
            ratio *= row[0];
            std::copy (row + 1, row + 1 + voice::kBands, targets[t].envelope.harmonic.begin());
            std::copy (row + 1 + voice::kBands, row + 1 + 2 * voice::kBands, targets[t].envelope.noise.begin());
        }
        targets[t].f0 = track.f0[t] * ratio;
        targets[t].slope = track.f0[t] * ratio * 0.693147 * track.slope[t];
    }
    voice::renderRecording (x.data(), (int) x.size(), rate, track, targets, (float) texture, y);
    tools::AudioData out;
    out.sampleRate = rate;
    out.channels = { y };
    return tools::writeWavFloat32 (argv[3], out, error) ? 0 : 1;
}
bool readFloats (const std::string& path, std::vector<float>& out)
{
    std::ifstream f (path, std::ios::binary | std::ios::ate);
    if (! f)
        return false;
    out.resize ((std::size_t) f.tellg() / sizeof (float));
    f.seekg (0);
    f.read (reinterpret_cast<char*> (out.data()), (std::streamsize) (out.size() * sizeof (float)));
    return (bool) f;
}

bool readTake (const std::string& wav, const std::string& content, const voice::TrackSettings& settings, voice::ReferenceTake& take, std::vector<float>& audio, double& rate, std::string& error)
{
    if (! readMono (wav, audio, rate, error))
        return false;
    voice::analyseRecording (audio.data(), (int) audio.size(), rate, settings, take.track);
    std::vector<float> c;
    if (! readFloats (content, c))
    {
        error = "cannot read " + content;
        return false;
    }
    take.content.resize (c.size() / (std::size_t) voice::kContent);
    for (std::size_t i = 0; i < take.content.size(); ++i)
        std::copy_n (c.data() + i * (std::size_t) voice::kContent, voice::kContent, take.content[i].begin());
    return true;
}

int listenTo (int argc, char** argv)
{
    if (argc < 5)
        return 2;
    std::string error;
    std::ifstream f (argv[2], std::ios::binary);
    const std::vector<char> bytes ((std::istreambuf_iterator<char> (f)), {});
    const auto net = voice::ListenerNet::read (bytes.data(), bytes.size(), error, true);
    std::vector<float> x;
    double rate = 0.0;
    if (net == nullptr || ! readMono (argv[3], x, rate, error))
    {
        std::fprintf (stderr, "%s\n", error.c_str());
        return 1;
    }
    voice::TrackSettings settings;
    if (argc > 6)
    {
        settings.lowestHz = std::atof (argv[5]);
        settings.highestHz = std::atof (argv[6]);
    }
    voice::Track t;
    voice::analyseRecording (x.data(), (int) x.size(), rate, settings, t);
    voice::VoiceNormal normal;
    (void) voice::normalOf ({ &t }, normal);
    const auto c = voice::listen (net, t, normal.top);
    std::ofstream o (argv[4], std::ios::binary);
    o.write (reinterpret_cast<const char*> (c.data()), (std::streamsize) (c.size() * sizeof (c[0])));
    return o ? 0 : 1;
}

int mendFile (int argc, char** argv)
{
    if (argc < 5)
        return 2;
    std::string error;
    std::ifstream f (argv[2], std::ios::binary);
    const std::vector<char> bytes ((std::istreambuf_iterator<char> (f)), {});
    const auto net = voice::MenderNet::read (bytes.data(), bytes.size(), error, true);
    std::vector<float> x;
    double rate = 0.0;
    if (net == nullptr || ! readMono (argv[3], x, rate, error))
        return std::fprintf (stderr, "%s\n", error.c_str()), 1;
    const auto number = [&] (int i, double otherwise) { return argc > i ? std::atof (argv[i]) : otherwise; };
    voice::TrackSettings settings;
    settings.lowestHz = number (5, settings.lowestHz);
    settings.highestHz = number (6, settings.highestHz);
    voice::Track t;
    voice::analyseRecording (x.data(), (int) x.size(), rate, settings, t);
    voice::VoiceNormal normal;
    (void) voice::normalOf ({ &t }, normal);
    const voice::MendSettings how { true, number (7, 0.5), number (8, 1.0), number (9, 0.0) };
    voice::DamagePicture picture;
    voice::Restorer restorer;
    voice::FrameStream stream;
    stream.prepare (net);
    std::array<float, (std::size_t) voice::MenderNet::kInput> in {};
    std::vector<float> out ((std::size_t) t.frames() * 480, 0.0f);
    std::array<float, (std::size_t) voice::MenderNet::kOutput> said {};
    for (int k = 0; k < t.frames() + net->lookahead; ++k)
    {
        const auto i = (std::size_t) k;
        if (k < t.frames())
            picture.see (t.envelope[i], t.plain[i], t.f0[i], t.voicing[i], t.loudness[i], normal.top, in.data());
        const int at = stream.push (k < t.frames() ? in.data() : nullptr, said.data());
        if (at < 0 || at >= t.frames())
            continue;
        const auto a = (std::size_t) at;
        voice::Envelope mended;
        restorer.mend (t.envelope[a], { t.f0[a], t.loudness[a], normal.top, normal.mu, false }, said.data(), said.data() + voice::kEnvelope, how, mended);
        float* row = out.data() + a * 480;
        std::copy (said.begin(), said.end(), row);
        std::copy (mended.harmonic.begin(), mended.harmonic.end(), row + 320);
        std::copy (mended.noise.begin(), mended.noise.end(), row + 400);
    }
    std::ofstream o (argv[4], std::ios::binary);
    o.write (reinterpret_cast<const char*> (out.data()), (std::streamsize) (out.size() * sizeof (float)));
    return o ? 0 : 1;
}

int surfaces (int argc, char** argv)
{
    if (argc < 3)
        return 2;
    std::ifstream list (argv[2]);
    std::vector<std::string> jobs;
    for (std::string line; std::getline (list, line);)
        if (! line.empty())
            jobs.push_back (line);
    std::atomic<int> next { 0 }, failed { 0 };
    const auto work = [&] {
        for (int j = next++; j < (int) jobs.size(); j = next++)
        {
            const auto p = split (jobs[(std::size_t) j], '|');
            std::vector<float> x;
            double rate = 0.0;
            std::string why;
            if (p.size() < 4 || ! readMono (p[0], x, rate, why))
            {
                ++failed;
                continue;
            }
            voice::TrackSettings settings;
            settings.lowestHz = std::atof (p[2].c_str());
            settings.highestHz = std::atof (p[3].c_str());
            voice::Track t;
            voice::analyseRecording (x.data(), (int) x.size(), rate, settings, t);
            const auto s = large::surfaceOf (x, rate, t);
            std::ofstream (p[1], std::ios::binary).write (reinterpret_cast<const char*> (s.data()), (std::streamsize) (s.size() * sizeof (float)));
        }
    };
    std::vector<std::thread> pool;
    for (int i = 0; i < (argc > 3 ? std::max (1, std::atoi (argv[3])) : 4); ++i)
        pool.emplace_back (work);
    for (auto& t : pool)
        t.join();
    return failed == 0 ? 0 : 1;
}

int clone (int argc, char** argv)
{
    if (argc < 4)
        return 2;
    std::string error;
    std::ifstream f (argv[2], std::ios::binary);
    const std::vector<char> bytes ((std::istreambuf_iterator<char> (f)), {});
    const auto core = voice::CoreNet::read (bytes.data(), bytes.size(), error, true);
    if (core == nullptr)
    {
        std::fprintf (stderr, "%s\n", error.c_str());
        return 1;
    }
    std::ifstream list (argv[3]);
    std::vector<std::string> jobs;
    for (std::string line; std::getline (list, line);)
        if (! line.empty())
            jobs.push_back (line);
    std::atomic<int> next { 0 }, failed { 0 };
    std::mutex say;
    const auto work = [&] {
        for (int j = next++; j < (int) jobs.size(); j = next++)
        {
            std::string why;
            const auto run = [&]() -> bool {
                const auto p = split (jobs[(std::size_t) j], '|');
                if (p.size() < 7)
                {
                    why = "seven fields expected";
                    return false;
                }
                voice::TrackSettings settings;
                settings.lowestHz = std::atof (p[5].c_str());
                settings.highestHz = std::atof (p[6].c_str());
                std::vector<float> x, dummy;
                double rate = 0.0, other = 0.0;
                voice::ReferenceTake source;
                if (! readTake (p[0], p[1], settings, source, x, rate, why))
                    return false;
                const auto refs = split (p[4], ';');
                std::vector<voice::ReferenceTake> takes (refs.size() / 2);
                for (std::size_t i = 0; i < takes.size(); ++i)
                    if (! readTake (refs[2 * i], refs[2 * i + 1], settings, takes[i], dummy, other, why))
                        return false;
                const auto model = voice::buildVoice (core, takes, 1.0, why);
                voice::VoiceNormal normal;
                if (model == nullptr || ! voice::normalOf ({ &source.track }, normal))
                    return false;
                double octaves = std::atof (p[3].c_str()) / 12.0;
                if (p[3] == "match")
                    octaves = model->normal.mu - normal.mu;
                else if (p[3] == "octave")
                    octaves = std::round (model->normal.mu - normal.mu);
                const std::vector<double> ratio ((std::size_t) source.track.frames(), std::exp2 (octaves));
                const auto answers = voice::askVoice (*model, source, normal, ratio);
                std::vector<float> y;
                voice::renderRecording (x.data(), (int) x.size(), rate, source.track, voice::targetsFrom (answers, source.track, ratio), 1.0f, y);
                if (p.size() > 7)
                {
                    std::ofstream o (p[7], std::ios::binary);
                    for (std::size_t i = 0; i < answers.envelope.size(); ++i)
                    {
                        o.write (reinterpret_cast<const char*> (answers.envelope[i].data()), sizeof (answers.envelope[i]));
                        o.write (reinterpret_cast<const char*> (&answers.confidence[i]), sizeof (float));
                    }
                }
                if (p.size() > 8)
                    std::ofstream (p[8], std::ios::binary).write (reinterpret_cast<const char*> (answers.said.data()), (std::streamsize) (answers.said.size() * sizeof (answers.said[0])));
                tools::AudioData out;
                out.sampleRate = rate;
                out.channels = { y };
                return tools::writeWavFloat32 (p[2], out, why);
            };
            if (! run())
            {
                ++failed;
                const std::scoped_lock guard (say);
                std::fprintf (stderr, "failed: %s (%s)\n", jobs[(std::size_t) j].c_str(), why.c_str());
            }
        }
    };
    std::vector<std::thread> pool;
    for (int i = 0; i < (argc > 4 ? std::max (1, std::atoi (argv[4])) : 1); ++i)
        pool.emplace_back (work);
    for (auto& t : pool)
        t.join();
    std::printf ("%d conversions, %d failed\n", (int) jobs.size(), failed.load());
    return failed == 0 ? 0 : 1;
}

/** The networks of a folder with the same settings as in the plug-in (Source/Networks/NetworkStore.cpp). */
std::array<voice::QualitySetup, (std::size_t) voice::kNumQualities> setupsFrom (const std::string& folder, std::string& error)
{
    std::array<voice::QualitySetup, (std::size_t) voice::kNumQualities> setups;
    const char* names[] = { "live", "balanced", "high" };
    const int lookahead[] = { 0, 4, 16 };
    const double lowest[] = { 75.0, 65.0, 60.0 }, reach[] = { 0.006, 0.015, 0.03 };
    const auto bytesOf = [] (const std::string& path) {
        std::ifstream f (path, std::ios::binary);
        return std::vector<char> ((std::istreambuf_iterator<char> (f)), {});
    };
    for (std::size_t q = 0; q < setups.size(); ++q)
    {
        auto& s = setups[q];
        const auto l = bytesOf (folder + "/listener_" + names[q] + ".zvn"), c = bytesOf (folder + "/core_" + names[q] + ".zvn");
        if (! l.empty())
            s.listener = voice::ListenerNet::read (l.data(), l.size(), error);
        if (! c.empty())
            s.core = voice::CoreNet::read (c.data(), c.size(), error);
        if (const auto m = bytesOf (folder + "/mender_" + names[q] + ".zvn"); ! m.empty())
            s.mender = voice::MenderNet::read (m.data(), m.size(), error);
        s.pitchLookahead = lookahead[q];
        s.lowestHz = lowest[q];
        s.slopeReach = reach[q];
        s.quick = q == 0;
    }
    return setups;
}

int latency (int argc, char** argv)
{
    if (argc < 3)
        return 2;
    std::string error;
    const auto setups = setupsFrom (argv[2], error);
    for (const double rate : { 44100.0, 48000.0, 88200.0, 96000.0, 192000.0 })
    {
        std::printf ("%6.0f Hz", rate);
        for (const auto& s : setups)
        {
            const auto p = std::make_unique<voice::Pipeline>();
            p->prepare (rate, s);
            std::printf ("  %6d samples = %6.1f ms%s", p->latency(), 1000.0 * p->latency() / rate, s.ready() ? "" : " (no networks)");
        }
        std::printf ("\n");
    }
    return 0;
}

/** The voice of a recording becomes its own target: what a conversion costs does not depend on whom it is. */
int cost (int argc, char** argv)
{
    if (argc < 4)
        return 2;
    std::string error;
    const auto setups = setupsFrom (argv[2], error);
    std::vector<float> x;
    double rate = 0.0;
    if (! readMono (argv[3], x, rate, error))
    {
        std::fprintf (stderr, "%s\n", error.c_str());
        return 1;
    }
    x.resize (std::min (x.size(), (std::size_t) (12.0 * rate)));
    std::vector<voice::ReferenceTake> takes (1);
    voice::analyseRecording (x.data(), (int) x.size(), rate, {}, takes[0].track);
    voice::VoiceNormal normal;
    if (! voice::normalOf ({ &takes[0].track }, normal))
        return 1;
    constexpr int kBlock = 64;
    for (std::size_t q = 0; q < setups.size(); ++q)
    {
        if (! setups[q].ready())
            continue;
        takes[0].content = voice::listen (setups[q].listener, takes[0].track, normal.top);
        auto set = std::make_shared<voice::VoiceSet>();
        set->model[q] = voice::buildVoice (setups[q].core, takes, 1.0, error);
        std::printf ("quality %d:", (int) q);
        for (const int lanes : { 1, 2 })
        {
            voice::VoiceEngine engine;
            voice::ParamSet p;
            p.set (voice::Param::Quality, (double) q);
            p.set (voice::Param::LayerOn, lanes - 1);
            engine.setParameters (p);
            engine.prepare (rate, kBlock, setups);
            engine.setVoice (voice::VoiceEngine::TargetA, set);
            // The longest call of three equal runs, each taken at its fastest: what the engine needs, not what the computer did beside it.
            std::vector<double> calls (x.size() / kBlock, 1.0e9);
            double best = 1.0e9;
            for (int run = 0; run < 3; ++run)
            {
                engine.reset();
                auto y = x;
                double all = 0.0;
                for (std::size_t b = 0; b < calls.size(); ++b)
                {
                    float* io[] { y.data() + b * kBlock };
                    const auto t0 = std::chrono::steady_clock::now();
                    engine.process (io, 1, kBlock);
                    const double us = std::chrono::duration<double, std::micro> (std::chrono::steady_clock::now() - t0).count();
                    calls[b] = std::min (calls[b], us);
                    all += us;
                }
                best = std::min (best, all);
            }
            std::sort (calls.begin(), calls.end());
            std::printf ("  %d lane%s %5.1f %% of a core, longest call of %d samples %4.0f of %4.0f us", lanes, lanes > 1 ? "s" : " ", 100.0 * best * 1.0e-6 * rate / ((double) calls.size() * kBlock), kBlock, calls.back(), 1.0e6 * kBlock / rate);
        }
        std::printf ("\n");
    }
    return 0;
}

int perform (int argc, char** argv)
{
    if (argc < 4)
        return 2;
    std::string error;
    const auto setups = setupsFrom (argv[2], error);
    std::ifstream list (argv[3]);
    std::vector<std::string> jobs;
    for (std::string line; std::getline (list, line);)
        if (! line.empty())
            jobs.push_back (line);
    std::atomic<int> next { 0 }, failed { 0 };
    std::mutex say;
    const auto work = [&] {
        for (int j = next++; j < (int) jobs.size(); j = next++)
        {
            std::string why;
            const auto run = [&]() -> bool {
                const auto p = split (jobs[(std::size_t) j], '|');
                if (p.size() < 5)
                {
                    why = "five fields expected";
                    return false;
                }
                voice::ParamSet params;
                if (p.size() > 5)
                    for (const auto& pair : split (p[5], ';'))
                    {
                        const auto kv = split (pair, '=');
                        bool known = pair.empty();
                        for (int i = 0; i < voice::kNumParams && kv.size() == 2; ++i)
                            if (kv[0] == voice::paramInfo ((voice::Param) i).id)
                            {
                                params.set ((voice::Param) i, std::atof (kv[1].c_str()));
                                known = true;
                            }
                        if (! known)
                        {
                            why = "unknown parameter " + pair;
                            return false;
                        }
                    }
                const auto quality = (std::size_t) params.choice (voice::Param::Quality);
                const bool restoring = params.on (voice::Param::RestoreOn), changing = ! p[2].empty();
                if (changing ? ! setups[quality].ready() : ! restoring)
                {
                    why = "no networks for this quality";
                    return false;
                }
                voice::TrackSettings settings;
                settings.lowestHz = std::atof (p[3].c_str());
                settings.highestHz = std::atof (p[4].c_str());
                std::vector<voice::ReferenceTake> takes;
                std::vector<const voice::Track*> tracks;
                const auto refs = changing ? split (p[2], ';') : std::vector<std::string> {};
                takes.resize (refs.size());
                std::vector<float> x;
                double rate = 0.0;
                for (std::size_t i = 0; i < refs.size(); ++i)
                {
                    if (! readMono (refs[i], x, rate, why))
                        return false;
                    voice::analyseRecording (x.data(), (int) x.size(), rate, settings, takes[i].track);
                    if (argc > 6 && ! setups[quality].core->finish.surface.empty())
                        takes[i].surface = large::surfaceOf (x, rate, takes[i].track);
                    tracks.push_back (&takes[i].track);
                }
                voice::VoiceNormal normal;
                if (changing && ! voice::normalOf (tracks, normal))
                {
                    why = "no voice in the reference";
                    return false;
                }
                for (auto& t : takes)
                    t.content = voice::listen (setups[quality].listener, t.track, normal.top);
                std::shared_ptr<voice::VoiceSet> set;
                if (changing)
                {
                    set = std::make_shared<voice::VoiceSet>();
                    set->model[quality] = voice::buildVoice (setups[quality].core, takes, 1.0, why);
                    if (set->model[quality] == nullptr)
                        return false;
                }
                if (! readMono (p[0], x, rate, why))
                    return false;
                // The source's own normal from the whole recording, as a session has it after the first seconds.
                voice::Track own;
                voice::analyseRecording (x.data(), (int) x.size(), rate, settings, own);
                voice::KnownSource profile;
                if (! voice::knowSource (own, profile))
                {
                    why = "no voice in the source";
                    return false;
                }
                std::array<voice::QualitySetup, (std::size_t) voice::kNumQualities> only;
                only[quality] = setups[quality]; // the others pass through and cost nothing
                voice::VoiceEngine engine;
                engine.setParameters (params);
                engine.prepare (rate, 512, only);
                engine.setParameters (params);
                engine.setProfile (&profile);
                engine.setVoice (voice::VoiceEngine::TargetA, set);
                engine.reset();
                const int late = engine.latency();
                const auto n = x.size();
                const auto pass = [&] (std::vector<float> io) {
                    io.resize (n + (std::size_t) late + 512, 0.0f);
                    for (std::size_t at = 0; at + 512 <= io.size(); at += 512)
                    {
                        float* c[] { io.data() + at };
                        engine.process (c, 1, 512);
                    }
                    return io;
                };
                if (restoring) // what is normal for the restored voice is heard in a walk of its own
                {
                    engine.setProfile (nullptr);
                    (void) pass (x);
                    const auto& f = engine.telemetry().frame;
                    profile = { f.normal, ! f.heardSpeech, true, f.colour };
                    engine.setProfile (&profile);
                    engine.reset();
                }
                if (argc > 6)
                {
                    // One after the other: a card has room for one of the big networks.
                    static std::mutex card;
                    const std::scoped_lock guard (card);
                    large::LargeNets nets ({ ZYGOTE_ORT_LIBRARY, argv[5], std::atoi (argv[6]), 4 });
                    std::vector<large::PitchHint> hints;
                    std::array<std::vector<voice::TargetFrame>, 2> targets;
                    std::array<std::vector<float>, 2> heard;
                    std::array<std::vector<std::array<float, (std::size_t) voice::kSurface>>, 2> beyond;
                    if (! nets.pitch (large::resample (x, rate, 16000.0), hints, nullptr, why))
                        return false;
                    engine.offline.hints = &hints;
                    engine.offline.targets = &targets;
                    engine.offline.surfaces = &beyond;
                    engine.offline.heard = &heard;
                    (void) pass (x);
                    std::vector<float> fresh;
                    if (! large::renew (nets, { &targets[0], &heard[0], &beyond[0] }, params.unit (voice::Param::Texture), rate, n, fresh, nullptr, why))
                        return false;
                    engine.offline = {};
                    engine.offline.sound[0] = &fresh;
                    engine.reset();
                    x = pass (std::move (x));
                }
                else
                {
                    std::array<std::vector<voice::TargetFrame>, 2> asked;
                    if (p.size() > 6) // a seventh field: what the voice was asked to be, 161 numbers for every frame
                        engine.offline.targets = &asked;
                    x = pass (std::move (x));
                    if (p.size() > 6)
                    {
                        std::ofstream o (p[6], std::ios::binary);
                        for (const auto& t : asked[0])
                        {
                            const auto f0 = (float) t.f0;
                            o.write (reinterpret_cast<const char*> (&f0), sizeof (f0));
                            o.write (reinterpret_cast<const char*> (t.envelope.harmonic.data()), sizeof (t.envelope.harmonic));
                            o.write (reinterpret_cast<const char*> (t.envelope.noise.data()), sizeof (t.envelope.noise));
                        }
                    }
                }
                tools::AudioData out;
                out.sampleRate = rate;
                out.channels = { std::vector<float> (x.begin() + late, x.begin() + late + (std::ptrdiff_t) n) };
                return tools::writeWavFloat32 (p[1], out, why);
            };
            if (! run())
            {
                ++failed;
                const std::scoped_lock guard (say);
                std::fprintf (stderr, "failed: %s (%s)\n", jobs[(std::size_t) j].c_str(), why.c_str());
            }
        }
    };
    std::vector<std::thread> pool;
    for (int i = 0; i < (argc > 4 ? std::max (1, std::atoi (argv[4])) : 1); ++i)
        pool.emplace_back (work);
    for (auto& t : pool)
        t.join();
    std::printf ("%d conversions, %d failed\n", (int) jobs.size(), failed.load());
    return failed == 0 ? 0 : 1;
}

} // namespace

int tensors (int argc, char** argv)
{
    std::string error;
    const auto f = argc > 2 ? weights::TensorFile::open (weights::fromFile (argv[2]), error) : nullptr;
    if (f == nullptr)
        return std::fprintf (stderr, "%s\n", error.c_str()), 1;
    std::vector<std::uint32_t> table (256);
    for (std::uint32_t i = 0; i < 256; ++i)
    {
        std::uint32_t c = i;
        for (int k = 0; k < 8; ++k)
            c = (c >> 1) ^ ((c & 1) != 0 ? 0xedb88320u : 0u);
        table[i] = c;
    }
    std::vector<float> x;
    for (const auto& t : f->tensors())
    {
        if (! f->read (t, x))
            return std::fprintf (stderr, "%s cannot be read\n", t.name.c_str()), 1;
        std::uint32_t c = 0xffffffffu;
        const auto* b = reinterpret_cast<const std::uint8_t*> (x.data());
        for (std::size_t i = 0; i < 4 * x.size(); ++i)
            c = table[(c ^ b[i]) & 255] ^ (c >> 8);
        std::string shape;
        for (const auto s : t.shape)
            shape += (shape.empty() ? "" : ",") + std::to_string (s);
        std::printf ("%s|%s|%08x\n", t.name.c_str(), shape.c_str(), c ^ 0xffffffffu);
    }
    return 0;
}

std::string textOf (const std::filesystem::path& p)
{
    std::ifstream in (p, std::ios::binary);
    return { std::istreambuf_iterator<char> (in), {} };
}

double secondsSince (std::chrono::steady_clock::time_point t)
{
    return std::chrono::duration<double> (std::chrono::steady_clock::now() - t).count();
}

int install (int argc, char** argv)
{
    if (argc < 6)
        return 2;
    const std::filesystem::path from = argv[2], to = argv[5];
    const std::string name = argv[3];
    const auto recipe = large::Recipe::read (name, textOf (from / (name + ".txt")));
    if (! recipe)
        return std::fprintf (stderr, "no table for %s\n", name.c_str()), 1;
    std::filesystem::create_directories (to);
    std::string error;
    const auto t = std::chrono::steady_clock::now();
    if (! large::install (*recipe, argv[4], to / (name + ".weights"), nullptr, error))
        return std::fprintf (stderr, "%s\n", error.c_str()), 1;
    for (const char* e : { ".onnx", ".txt", ".check" })
        std::filesystem::copy_file (from / (name + e), to / (name + e), std::filesystem::copy_options::overwrite_existing);
    if (std::filesystem::exists (from / (name + ".card.onnx")))
        std::filesystem::copy_file (from / (name + ".card.onnx"), to / (name + ".card.onnx"), std::filesystem::copy_options::overwrite_existing);
    std::printf ("%s: %d tensors laid down in %.1f s\n", name.c_str(), (int) recipe->pieces.size(), secondsSince (t));
    return 0;
}

int graph (int argc, char** argv)
{
    if (argc < 4)
        return 2;
    const std::filesystem::path folder = argv[2];
    const std::string name = argv[3];
    std::string error;
    const auto recipe = large::Recipe::read (name, textOf (folder / (name + ".txt")));
    const auto bytes = textOf (folder / (name + ".check"));
    std::vector<float> numbers (bytes.size() / 4);
    std::memcpy (numbers.data(), bytes.data(), numbers.size() * 4);
    const auto runtime = large::Runtime::open (ZYGOTE_ORT_LIBRARY, error);
    if (runtime == nullptr || ! recipe)
        return std::fprintf (stderr, "%s\n", error.c_str()), 1;
    large::Runtime::Options o;
    o.card = argc > 4 ? std::atoi (argv[4]) : -1;
    o.threads = argc > 5 ? std::atoi (argv[5]) : 4;
    auto t = std::chrono::steady_clock::now();
    const auto own = folder / (name + ".card.onnx");
    const auto net = runtime->network (o.card >= 0 && std::filesystem::exists (own) ? own : folder / (name + ".onnx"), o, error);
    const double opened = secondsSince (t);
    large::Distance far;
    if (net == nullptr || ! large::check (*net, *recipe, numbers, far, error))
        return std::fprintf (stderr, "%s\n", error.c_str()), 1;
    std::printf ("%s, ONNX Runtime %s, %s: opened in %.1f s, %.2e of the laboratory's answers away in the mean, largest difference %.1e, loudest answer %.2f\n", name.c_str(), runtime->version().c_str(), o.card < 0 ? "processor" : "card", opened, far.share, far.worst, far.loudest);
    if (argc > 6 && recipe->inputs.size() == 1)
    {
        // The input of the check again and again until it is as long as asked for.
        const auto want = (std::int64_t) std::atoi (argv[6]);
        large::Array x { recipe->inputs[0], {} };
        const auto rows = x.shape.size() == 3 ? x.shape[1] : 1, old = x.shape.back();
        x.shape.back() = want;
        for (std::int64_t r = 0; r < rows; ++r)
            for (std::int64_t i = 0; i < want; ++i)
                x.data.push_back (numbers[(std::size_t) (r * old + i % old)]);
        o.sizes = { { recipe->inputs[0].size() == 3 ? "frames" : "samples", want } };
        t = std::chrono::steady_clock::now();
        const auto fixed = runtime->network (folder / (name + ".onnx"), o, error);
        std::printf ("  opened for %d in %.1f s\n", (int) want, secondsSince (t));
        std::vector<large::Array> y;
        for (int k = 0; k < 3 && fixed != nullptr; ++k)
        {
            t = std::chrono::steady_clock::now();
            if (! fixed->run ({ x }, y, error))
                break;
            std::printf ("  run %d: %.3f s\n", k + 1, secondsSince (t));
        }
        if (! error.empty())
            return std::fprintf (stderr, "%s\n", error.c_str()), 1;
    }
    return (o.card < 0 ? far.same() : far.close()) ? 0 : 1;
}

int largeNets (int argc, char** argv)
{
    if (argc < 5)
        return 2;
    std::vector<float> x;
    double rate = 0.0;
    std::string error;
    if (! readMono (argv[3], x, rate, error))
        return std::fprintf (stderr, "%s\n", error.c_str()), 1;
    large::LargeNets nets ({ ZYGOTE_ORT_LIBRARY, argv[2], argc > 5 ? std::atoi (argv[5]) : -1, 4 });
    const auto x44 = large::resample (x, rate, 44100.0), x16 = large::resample (x, rate, 16000.0);
    const std::string stem = argv[4];
    const auto write = [&] (const char* end, const void* p, std::size_t bytes) { std::ofstream (stem + end, std::ios::binary).write (static_cast<const char*> (p), (std::streamsize) bytes); };
    std::vector<std::array<float, 256>> c;
    std::vector<large::PitchHint> p;
    std::vector<float> y;
    const auto mel = large::melForSound (x44);
    auto t = std::chrono::steady_clock::now();
    const auto lap = [&] { const double s = secondsSince (t); t = std::chrono::steady_clock::now(); return s; };
    if (! nets.content (x16, mel.frames, c, nullptr, error))
        return std::fprintf (stderr, "%s\n", error.c_str()), 1;
    const double a = lap();
    if (! nets.pitch (x16, p, nullptr, error))
        return std::fprintf (stderr, "%s\n", error.c_str()), 1;
    const double b = lap();
    if (! nets.sound (mel, y, nullptr, error))
        return std::fprintf (stderr, "%s\n", error.c_str()), 1;
    std::printf ("%.1f s of sound: content %.2f s, pitch %.2f s, sound %.2f s\n", (double) x.size() / rate, a, b, lap());
    write (".content", c.data(), c.size() * sizeof (c[0]));
    write (".pitch", p.data(), p.size() * sizeof (p[0]));
    write (".mel", mel.rows.data(), mel.rows.size() * sizeof (float));
    tools::AudioData out;
    out.sampleRate = 44100.0;
    out.channels = { y };
    return tools::writeWavFloat32 (stem + ".wav", out, error) ? 0 : 1;
}

void show (const large::Script& s)
{
    std::printf ("%s |", s.language.c_str());
    for (const auto& w : s.words)
        std::printf (" %s[%.2f-%.2f %.0f%%]", w.text.c_str(), w.start, w.end, 100.0 * w.sure);
    std::printf ("\n");
}

/** live <folder of the graphs> <card, -1: processor> <rows of the voice> <of the past> <of a chunk> <ahead> [times]: how long the network of the engine for files takes when it works a moment at a time
    (ML/zvista/live_graphs.py): what it is asked, and what it is told when a chunk is finished */
int liveSpeed (int argc, char** argv)
{
    if (argc < 8)
        return 2;
    std::string error;
    const auto fail = [&error] { return std::fprintf (stderr, "%s\n", error.c_str()), 1; };
    const std::filesystem::path folder = argv[2];
    const int card = std::atoi (argv[3]), m = std::atoi (argv[4]), past = std::atoi (argv[5]), c = std::atoi (argv[6]), a = std::atoi (argv[7]), times = argc > 8 ? std::atoi (argv[8]) : 40;
    large::LargeNets nets ({ ZYGOTE_ORT_LIBRARY, folder, card, 6 });
    std::mt19937 dice (1);
    std::normal_distribution<float> one (0.0f, 0.5f);
    const auto given = [&] (std::int64_t n, float filled) {
        std::vector<large::Array> g { { { 1, n, 128 }, {} }, { { 1, n, 128 }, {} }, { { 1, n, 768 }, {} }, { { 1, 192 }, {} }, { { 1, 1 }, {} }, { { 1, n + 4, 51 }, {} }, { { 1, 1 }, {} } };
        for (auto& v : g)
        {
            std::int64_t count = 1;
            for (const auto s : v.shape)
                count *= s;
            v.data.resize ((std::size_t) count);
            for (auto& x : v.data)
                x = one (dice);
        }
        g[4].data = { 0.3f };
        g[6].data = { filled };
        return g;
    };
    const auto open = [&] (const std::string& name) { return nets.open (folder / (name + (card >= 0 ? ".card.onnx" : ".onnx")), {}, error); };
    constexpr std::size_t kMemory = 34;
    large::Memory memory;
    std::vector<large::Array> y;
    auto t = std::chrono::steady_clock::now();
    {
        const auto first = open ("live_example_" + std::to_string (m));
        if (first == nullptr)
            return fail();
        const double opened = secondsSince (t);
        t = std::chrono::steady_clock::now();
        auto voice = given (m, 0.0f);
        voice.pop_back(); // nothing has been said yet, and the graph does not ask how much
        if (! first->run (voice, { 1, kMemory, false }, memory, y, error))
            return fail();
        std::printf ("the voice, %d rows: opened in %.2f s, told in %.0f ms\n", m, opened, 1000.0 * secondsSince (t));
    }
    t = std::chrono::steady_clock::now();
    const auto live = open ("live_" + std::to_string (m) + "_" + std::to_string (past) + "_" + std::to_string (c) + "_" + std::to_string (a));
    if (live == nullptr)
        return fail();
    std::printf ("opened in %.2f s\n", secondsSince (t));
    std::vector<double> asked, told;
    const auto g = given (c + a, (float) past);
    for (int i = 0; i < times; ++i)
        for (int k = 0; k < 5; ++k)
        {
            t = std::chrono::steady_clock::now();
            if (! live->run (g, { 1, k == 4 ? kMemory : 0, true }, memory, y, error))
                return fail();
            (k == 4 ? told : asked).push_back (1000.0 * secondsSince (t));
        }
    for (auto* v : { &asked, &told })
    {
        v->erase (v->begin(), v->begin() + (std::ptrdiff_t) (v->size() / 4)); // the first ones plan and upload
        std::sort (v->begin(), v->end());
        std::printf ("%s: %.2f ms in the middle, %.2f at worst of twenty\n", v == &asked ? "asked" : "told ", (*v)[v->size() / 2], (*v)[v->size() * 19 / 20]);
    }
    std::printf ("a chunk of %.0f ms with four questions: %.1f ms\n", c * 512.0 / 44.1, 4.0 * asked[asked.size() / 2] + told[told.size() / 2]);
    return 0;
}

/** pace <folder of the big networks> <card> bigvgan <rows> | whisper 3000 | rmvpe <rows of 10 ms> ..: how long one question takes when the same size is asked again and again */
int pace (int argc, char** argv)
{
    std::string error;
    for (int i = 4; i + 1 < argc; i += 2)
    {
        const std::string name = argv[i];
        const std::int64_t n = std::atoi (argv[i + 1]), bands = name == "whisper" || name == "restorer_ear" ? 80 : 128;
        large::LargeNets nets ({ ZYGOTE_ORT_LIBRARY, argv[2], std::atoi (argv[3]), 6 });
        const auto net = nets.open (name.c_str(), { { "frames", n } }, error);
        std::vector<large::Array> y, x { { { 1, bands, n }, std::vector<float> ((std::size_t) (bands * n)) } };
        for (std::size_t k = 0; k < x[0].data.size(); ++k)
            x[0].data[k] = -3.0f + 2.0f * (float) std::sin (0.37 * (double) k);
        std::vector<double> took;
        for (int k = 0; net != nullptr && k < 24; ++k)
        {
            const auto t = std::chrono::steady_clock::now();
            if (! net->run (x, y, error))
                break;
            took.push_back (1000.0 * secondsSince (t));
        }
        if (took.size() < 24)
            return std::fprintf (stderr, "%s: %s\n", name.c_str(), error.c_str()), 1;
        took.erase (took.begin(), took.begin() + 6);
        std::sort (took.begin(), took.end());
        std::printf ("%s, %d: %.1f ms in the middle, %.1f at worst\n", name.c_str(), (int) n, took[took.size() / 2], took.back());
    }
    return 0;
}

/** vocoders <folder of the big networks> <card> <rows,rows,..> <recording.wav>..: does BigVGAN sing the same with 16 bits (bigvgan.live.card.onnx) as with 32? Both on the card, from the spectrogram of real
    recordings, for pieces of so many rows */
int vocoders (int argc, char** argv)
{
    if (argc < 6)
        return 2;
    std::string error;
    const std::filesystem::path folder = argv[2];
    for (const auto part : std::views::split (std::string_view (argv[4]), ','))
    {
        const std::int64_t count = std::atoi (std::string (part.begin(), part.end()).c_str());
        large::LargeNets nets ({ ZYGOTE_ORT_LIBRARY, argv[2], std::atoi (argv[3]), 6 });
        const auto fine = nets.open (folder / "bigvgan.onnx", { { "frames", count } }, error), quick = nets.open (folder / "bigvgan.live.card.onnx", { { "frames", count } }, error);
        if (fine == nullptr || quick == nullptr)
            return std::fprintf (stderr, "%s\n", error.c_str()), 1;
        for (int i = 5; i < argc; ++i)
        {
            std::vector<float> x;
            double rate = 0.0;
            if (! readMono (argv[i], x, rate, error))
                return std::fprintf (stderr, "%s\n", error.c_str()), 1;
            x = large::resample (x, rate, 44100.0);
            x.erase (x.begin(), x.begin() + (std::ptrdiff_t) std::min<std::size_t> (x.size() / 4, 44100));
            x.resize ((std::size_t) count * 512, 0.0f);
            const auto look = large::melForSound (x);
            large::Array mel { { 1, 128, count }, std::vector<float> ((std::size_t) count * 128) };
            for (std::size_t t = 0; t < (std::size_t) count; ++t)
                for (std::size_t b = 0; b < 128; ++b)
                    mel.data[b * (std::size_t) count + t] = look.rows[t * 128 + b];
            std::vector<large::Array> a, b;
            if (! fine->run ({ mel }, a, error) || ! quick->run ({ mel }, b, error))
                return std::fprintf (stderr, "%s\n", error.c_str()), 1;
            double power = 0.0, apart = 0.0, most = 0.0, loudest = 0.0;
            for (std::size_t k = 0; k < a[0].data.size(); ++k)
            {
                const double p = a[0].data[k], d = p - b[0].data[k];
                power += p * p;
                apart += d * d;
                most = std::max (most, std::abs (d));
                loudest = std::max (loudest, std::abs (p));
            }
            const double far = large::NaturalMoments::apart (large::melForSound (a[0].data).rows, large::melForSound (b[0].data).rows);
            std::printf ("%4d rows, %s: the difference lies %.1f dB under the sound, %.4f at the most (the sound goes up to %.2f); the spectrograms %.3f dB apart\n", (int) count,
                         std::filesystem::path (argv[i]).filename().string().c_str(), 10.0 * std::log10 (power / std::max (apart, 1.0e-20)), most, loudest, far);
        }
    }
    return 0;
}

/** stream <performance.wav> <voice.wav> <out.wav> <folder of the big networks> <card> <chunk> <ahead> [auto|song|speech|semitones] [mends 0|1] [noise.f32]: the live engine on a file, as fast as it goes; what comes out begins where the
    performance begins. @list.txt in place of the performance: lines "performance|out" or "performance|out|semitones", one after the other in the same voice, each as if it were the first */
int streamFile (int argc, char** argv)
{
    if (argc < 9)
        return 2;
    std::string error;
    const auto fail = [&error] { return std::fprintf (stderr, "%s\n", error.c_str()), 1; };
    std::vector<std::pair<std::string, std::string>> jobs { { argv[2], argv[4] } };
    if (argv[2][0] == '@')
    {
        jobs.clear();
        std::ifstream list (argv[2] + 1);
        for (std::string line; std::getline (list, line);)
            if (const auto p = line.find ('|'); p != std::string::npos)
                jobs.emplace_back (line.substr (0, p), line.substr (p + 1, line.find_last_not_of ("\r\n ") - p));
    }
    std::vector<float> x, r;
    double rx = 0.0, rr = 0.0;
    if (jobs.empty() || ! readMono (argv[3], r, rr, error))
        return fail();
    r = large::resample (r, rr, 44100.0);
    const large::LargeNets::Setup setup { ZYGOTE_ORT_LIBRARY, argv[5], std::atoi (argv[6]), 6 };
    const bool mends = argc > 10 && std::atoi (argv[10]) != 0;
    large::NaturalVoice voice;
    auto t = std::chrono::steady_clock::now();
    {
        large::LargeNets nets (setup);
        if (! large::NaturalVoice::make (nets, r, voice, nullptr, error, mends))
            return fail();
    }
    const double learnt = secondsSince (t);
    using Key = large::NaturalMoments::Key;
    auto talk = std::make_shared<large::NaturalMoments::Talk>();
    const std::string key = argc > 9 ? argv[9] : "auto";
    if (key != "auto" && key != "song" && key != "speech") // so many semitones, and nothing else
    {
        talk->key = Key::Kept;
        talk->semitones = (float) std::atof (key.c_str());
    }
    else
        talk->key = key == "song" ? Key::Song : key == "speech" ? Key::Speech : Key::Auto;
    t = std::chrono::steady_clock::now();
    auto m = large::NaturalMoments::open (setup, voice, { std::atoi (argv[7]), std::atoi (argv[8]) }, mends, mends, talk, nullptr, error);
    if (m == nullptr)
        return fail();
    std::printf ("voice listened to in %.1f s, ready to work in %.1f s\n", learnt, secondsSince (t));
    if (argc > 11)
    {
        std::ifstream in (argv[11], std::ios::binary | std::ios::ate);
        std::vector<float> noise ((std::size_t) in.tellg() / sizeof (float));
        in.seekg (0);
        in.read (reinterpret_cast<char*> (noise.data()), (std::streamsize) (noise.size() * sizeof (float)));
        m->beginFrom (std::move (noise));
    }
    for (auto& [performance, result] : jobs)
    {
    if (const auto p = result.find ('|'); p != std::string::npos)
    {
        talk->key = Key::Kept;
        talk->semitones = (float) std::atof (result.c_str() + p + 1);
        result.resize (p);
    }
    if (! readMono (performance.c_str(), x, rx, error))
        return fail();
    x = large::resample (x, rx, 44100.0);
    if (jobs.size() > 1)
    {
        for (auto& h : talk->his) // another performer
            h = 0.0f;
        m->reset();
    }
    const auto length = x.size();
    const auto step = (std::size_t) m->step(), all = step + (std::size_t) m->reach();
    x.resize ((length + step - 1) / step * step + all, 0.0f);
    std::vector<float> y (x.size());
    std::vector<double> took;
    for (std::size_t at = 0; at < length; at += step)
    {
        t = std::chrono::steady_clock::now();
        if (! m->next (x.data() + at, y.data() + at, error))
            return fail();
        took.push_back (1000.0 * secondsSince (t));
        if (! m->settle (error))
            return fail();
    }
    y.resize (length);
    std::sort (took.begin(), took.end());
    const auto& s = m->spent();
    const double each = 1000.0 / std::max (1, s.chunks);
    std::printf ("ms for a chunk: words %.1f, notes %.1f, guide %.1f, seen %.1f, walk %.1f, sound %.1f, after %.1f; and when it is out %.1f\n", each * s.words, each * s.notes, each * s.guide, each * s.seen, each * s.walk, each * s.sound, each * s.after, each * s.settle);
    std::printf ("%s, moved by %.1f semitones\n", talk->sings ? "a song" : "speech, as far as one can tell", talk->moved.load());
    std::printf ("%.0f ms of sound at a time: %.0f ms of work in the middle, %.0f at worst; %.0f %% of the time\n", 1000.0 * (double) step / 44100.0, took[took.size() / 2], took.back(), 100.0 * std::accumulate (took.begin(), took.end(), 0.0) / (1000.0 * (double) length / 44100.0));
    tools::AudioData out;
    out.sampleRate = 44100.0;
    out.channels = { y };
    if (! tools::writeWavFloat32 (result.c_str(), out, error))
        return fail();
    }
    return 0;
}

/** proof <folder of the big networks> <card> [live.check]: the live engine on a voice made of formulas, for another voice and for a mended one; writes what comes out, or says how far it is from what lies there */
int proof (int argc, char** argv)
{
    if (argc < 4)
        return 2;
    std::vector<float> all;
    std::string error;
    for (const bool mends : { false, true })
    {
        const auto t = std::chrono::steady_clock::now();
        std::vector<float> rows;
        if (! large::NaturalMoments::prove ({ ZYGOTE_ORT_LIBRARY, argv[2], std::atoi (argv[3]), 6 }, mends, rows, error))
            return std::fprintf (stderr, "%s\n", error.c_str()), 1;
        all.insert (all.end(), rows.begin(), rows.end());
        std::printf ("%s: %d rows, %.1f s\n", mends ? "mended" : "another voice", (int) rows.size() / 128, secondsSince (t));
    }
    if (argc > 4)
    {
        std::ifstream in (argv[4], std::ios::binary | std::ios::ate);
        std::vector<float> wanted (in ? (std::size_t) in.tellg() / sizeof (float) : 0);
        in.seekg (0);
        in.read (reinterpret_cast<char*> (wanted.data()), (std::streamsize) (wanted.size() * sizeof (float)));
        if (wanted.size() == all.size())
            return std::printf ("%.2f dB from what lies there\n", large::NaturalMoments::apart (all, wanted)), 0;
        std::ofstream (argv[4], std::ios::binary).write (reinterpret_cast<const char*> (all.data()), (std::streamsize) (all.size() * sizeof (float)));
        std::printf ("written\n");
    }
    return 0;
}

/** scribe <folder of the big networks> <card, -1: processor> <recording.wav> [language] [corrected text]: what is said, when, and how sure it is; "check" in place of a recording: the check of the installation */
int scribeText (int argc, char** argv)
{
    if (argc < 5)
        return 2;
    std::string error;
    const auto fail = [&error] { return std::fprintf (stderr, "%s\n", error.c_str()), 1; };
    large::LargeNets nets ({ ZYGOTE_ORT_LIBRARY, argv[2], std::atoi (argv[3]), 6 });
    auto t = std::chrono::steady_clock::now();
    if (std::string (argv[4]) == "check")
    {
        const auto raw = nets.beside ((std::string (large::scribe::kNets[2]) + ".check").c_str());
        std::vector<float> wanted (raw.size() / sizeof (float));
        std::memcpy (wanted.data(), raw.data(), wanted.size() * sizeof (float));
        double worst = 0.0;
        if (! large::scribe::check (nets, wanted, worst, error))
            return fail();
        std::printf ("largest difference from the laboratory %.4f, %.1f s\n", worst, secondsSince (t));
        return 0;
    }
    std::vector<float> x;
    double rate = 0.0;
    if (! readMono (argv[4], x, rate, error))
        return fail();
    const auto x16 = large::resample (x, rate, 16000.0);
    large::Script s;
    std::string when;
    const large::Progress watch = [&] (double p) {
        if (p * 10.0 > (double) when.size() / 11.0)
        {
            char text[16];
            std::snprintf (text, sizeof (text), " %4.2f:%5.1f", p, secondsSince (t));
            when += text;
        }
        return true;
    };
    if (! large::scribe::write (nets, x16, argc > 5 ? argv[5] : "", s, watch, error))
        return fail();
    show (s);
    std::printf ("%.1f s of sound written down in %.1f s (%s )\n", (double) x16.size() / 16000.0, secondsSince (t), when.c_str());
    if (argc > 6)
    {
        t = std::chrono::steady_clock::now();
        large::Script now;
        if (! large::scribe::correct (nets, x16, s, argv[6], false, now, nullptr, error))
            return fail();
        show (now);
        std::printf ("corrected in %.1f s\n", secondsSince (t));
    }
    return 0;
}

/** natural <performance.wav> <voice.wav> <out.wav> <folder of the big networks> [card] [name=value ..]: likeness, push, late, dynamics, after, semitones, seed,
    key (0 auto, 1 song, 2 speech), noise (a file of 128 numbers for every row), dump (a stem for what was heard) */
int naturalVoice (int argc, char** argv)
{
    if (argc < 6)
        return 2;
    std::string error;
    const auto fail = [&error] { return std::fprintf (stderr, "%s\n", error.c_str()), 1; };
    large::NaturalSettings s;
    std::vector<float> noise;
    std::string dump, words;
    for (int i = 7; i < argc; ++i)
    {
        const std::string a = argv[i];
        const auto p = a.find ('=');
        const auto name = a.substr (0, p), value = p == std::string::npos ? std::string() : a.substr (p + 1);
        if (name == "likeness") s.likeness = std::stod (value);
        else if (name == "push") s.push = std::stod (value);
        else if (name == "sung") s.sung = std::stod (value);
        else if (name == "until") s.until = std::stod (value);
        else if (name == "late") s.late = std::stoi (value);
        else if (name == "dynamics") s.dynamics = std::stod (value);
        else if (name == "tone") s.tone = std::stod (value);
        else if (name == "himself") s.himself = value == "1";
        else if (name == "words") words = value; // "scribe": what is said is written down first; otherwise a language for it
        else if (name == "spare") s.spare = std::stod (value);
        else if (name == "most") s.most = std::stod (value);
        else if (name == "attempts") s.attempts = std::stoi (value);
        else if (name == "height") s.height = std::stod (value);
        else if (name == "keep") s.keep = std::stod (value);
        else if (name == "window") s.window = std::stod (value);
        else if (name == "trust") s.trust = std::stod (value);
        else if (name == "breath") s.breath = std::stod (value);
        else if (name == "shut") s.shut = std::stod (value);
        else if (name == "glide") s.glide = std::stod (value);
        else if (name == "strict") s.strict = value == "1";
        else if (name == "after") s.after = std::stod (value);
        else if (name == "semitones") s.semitones = std::stod (value);
        else if (name == "seed") s.seed = (unsigned) std::stoul (value);
        else if (name == "key") s.key = (large::NaturalSettings::Key) std::stoi (value);
        else if (name == "dump") dump = value;
        else if (name == "noise")
        {
            std::ifstream f (value, std::ios::binary);
            for (float v; f.read (reinterpret_cast<char*> (&v), sizeof (v));)
                noise.push_back (v);
            s.noise = &noise;
        }
        else
            return error = "unknown: " + a, fail();
    }
    std::vector<float> x, r, y;
    double rx = 0.0, rr = 0.0;
    if (! readMono (argv[2], x, rx, error) || ! readMono (argv[3], r, rr, error))
        return fail();
    x = large::resample (x, rx, 44100.0);
    r = large::resample (r, rr, 44100.0);
    large::LargeNets nets ({ ZYGOTE_ORT_LIBRARY, argv[5], argc > 6 ? std::atoi (argv[6]) : -1, 4 });
    const auto t = std::chrono::steady_clock::now();
    large::NaturalVoice voice;
    large::Script said, saidThere; // in the performance, and in the voice
    if (! words.empty())
    {
        const auto tongue = words == "scribe" ? std::string() : words;
        if (! large::scribe::write (nets, large::resample (x, 44100.0, 16000.0), tongue, said, nullptr, error) || ! large::scribe::write (nets, large::resample (r, 44100.0, 16000.0), said.language, saidThere, nullptr, error))
            return fail();
        show (said);
        s.script = &said;
    }
    if (! large::NaturalVoice::make (nets, r, voice, nullptr, error, s.himself, words.empty() ? nullptr : &saidThere))
        return fail();
    const double learnt = secondsSince (t);
    std::string when; // how the time passes
    const large::Progress watch = [&] (double p) {
        char text[40];
        std::snprintf (text, sizeof (text), " %.2f:%.1f", p, secondsSince (t) - learnt);
        when += text;
        return true;
    };
    if (! large::convertNaturally (nets, voice, x, s, y, dump.empty() ? nullptr : watch, error))
        return fail();
    std::printf ("voice of %.1f s listened to in %.1f s, %.1f s converted in %.1f s%s\n", (double) r.size() / 44100.0, learnt, (double) x.size() / 44100.0, secondsSince (t) - learnt, when.c_str());
    if (! dump.empty())
    {
        const auto write = [&] (const char* e, const std::vector<float>& v) { std::ofstream (dump + e, std::ios::binary).write (reinterpret_cast<const char*> (v.data()), (std::streamsize) (v.size() * sizeof (float))); };
        write (".words", voice.heard.words);
        write (".hz", voice.heard.hz);
        write (".look", voice.heard.look.rows);
        write (".who", { voice.who.begin(), voice.who.end() });
    }
    tools::AudioData out;
    out.sampleRate = 44100.0;
    out.channels = { y };
    return tools::writeWavFloat32 (argv[4], out, error) ? 0 : fail();
}

/** Everything about voices of RVC and Applio:
    rvc add <voice.pth> <folder of the voice> <folder with the files of rvc.zip>
    rvc file <folder of the voice> <voice.index or -> <in.wav> <out.wav> <folder of the big networks> <card or -1> [name=value ..]     a whole recording, as Applio does it
    rvc live .. the same ..                                                                                                            a moment at a time, as fast as it goes
        names: pitch index envelope protect ear speaker autotune strength proposed wanted formants quefrency timbre high ceiling cleanup db formula hear=<folder of another ear>
               live: chunk ahead before silence voice (0: no gate for voices)
    rvc pitch <in.wav> <rmvpe|fcpe|crepe|swiftf0> <out.f64> <folder of the big networks> <card> [high] | clean <in.wav> <out.wav> <light|speech> <dB> <folder of the big networks>
    rvc bend <in.wav> <out.wav> <quefrency> <timbre> | gate <in.wav> <samples of a block> | index <voice.index> <rows.f32> <out.f32> <width> [near | whole] */
int rvcVoice (int argc, char** argv)
{
    std::string error;
    const auto fail = [&error] { return std::fprintf (stderr, "%s\n", error.c_str()), 1; };
    const std::string what = argc > 2 ? argv[2] : "";
    const auto bytesOf = [] (const std::filesystem::path& p) { std::ifstream f (p, std::ios::binary); return std::string ((std::istreambuf_iterator<char> (f)), {}); };
    const auto earOf = [] (const std::string& name) { for (int e = 0; e < large::kPitchEars; ++e) if (name == large::fileOf ((large::PitchEar) e)) return (large::PitchEar) e; return large::PitchEar::Rmvpe; };
    std::vector<float> x, y;
    double rate = 0.0;
    if (what == "index" && argc >= 7)
    {
        const int width = std::atoi (argv[6]);
        const auto index = large::RvcIndex::read (argv[3], width, error);
        if (index == nullptr)
            return fail();
        const auto raw = bytesOf (argv[4]);
        std::vector<float> rows (raw.size() / sizeof (float));
        std::memcpy (rows.data(), raw.data(), rows.size() * sizeof (float));
        const auto t = std::chrono::steady_clock::now();
        const int count = (int) rows.size() / width;
        if (argc > 7) // eight rows at a time, as the live engine asks
            for (int k = 0; k < count; k += 8)
                index->leanAll (rows.data() + (std::ptrdiff_t) k * width, std::min (8, count - k), 1.0f, argv[7][0] == 'w');
        else
            for (int k = 0; k < count; ++k)
                index->lean (rows.data() + (std::ptrdiff_t) k * width, 1.0f);
        std::printf ("%d of %d sounds in %.1f ms\n", count, (int) index->size(), 1000.0 * secondsSince (t));
        std::ofstream (argv[5], std::ios::binary).write (reinterpret_cast<const char*> (rows.data()), (std::streamsize) (rows.size() * sizeof (float)));
        return 0;
    }
    if (what == "add" && argc == 6)
    {
        const auto kind = large::RvcKind::of (argv[3], error);
        const std::filesystem::path graphs = argv[5];
        if (! kind || ! large::addRvcVoice (argv[3], *kind, argv[4], [&] (const std::string& n) { return bytesOf (graphs / n); }, nullptr, error))
            return fail();
        std::printf ("%s", kind->text().c_str());
        return 0;
    }
    if (what == "bend" && argc == 7)
    {
        if (! readMono (argv[3], x, rate, error))
            return fail();
        large::FormantShift().whole (x, std::atof (argv[5]), std::atof (argv[6]));
        tools::AudioData out;
        out.sampleRate = rate;
        out.channels = { x };
        return tools::writeWavFloat32 (argv[4], out, error) ? 0 : fail();
    }
    if (what == "gate" && argc == 5)
    {
        if (! readMono (argv[3], x, rate, error))
            return fail();
        x = large::resample (x, rate, 16000.0);
        large::Vad vad;
        const int block = std::atoi (argv[4]);
        for (int at = 0; at + block <= (int) x.size(); at += block)
            std::printf ("%d", vad.isSpeech (x.data() + at, block) ? 1 : 0);
        std::printf ("\n");
        return 0;
    }
    if (what == "pitch" && argc >= 8)
    {
        if (! readMono (argv[3], x, rate, error))
            return fail();
        large::LargeNets nets ({ ZYGOTE_ORT_LIBRARY, argv[6], std::atoi (argv[7]), 4 });
        std::vector<double> hz;
        const auto net = large::WholePitch::open (nets.where(), earOf (argv[4]), (double) x.size() / rate, error);
        if (net == nullptr || ! net->hear (large::resample (x, rate, 16000.0), argc > 8 ? (large::HighNotes) std::atoi (argv[8]) : large::HighNotes::Off, 1250.0, hz, nullptr, error))
            return fail();
        std::ofstream (argv[5], std::ios::binary).write (reinterpret_cast<const char*> (hz.data()), (std::streamsize) (hz.size() * sizeof (double)));
        return 0;
    }
    if (what == "clean" && argc == 8)
    {
        if (! readMono (argv[3], x, rate, error))
            return fail();
        large::LargeNets nets ({ ZYGOTE_ORT_LIBRARY, argv[7], -1, 4 });
        if (! large::cleanUp (nets, std::string (argv[5]) == "light" ? large::Cleanup::Light : large::Cleanup::Speech, std::atof (argv[6]), x, rate, nullptr, error))
            return fail();
        tools::AudioData out;
        out.sampleRate = rate;
        out.channels = { x };
        return tools::writeWavFloat32 (argv[4], out, error) ? 0 : fail();
    }
    if (argc < 9 || (what != "file" && what != "live"))
        return 2;
    large::RvcVoice voice;
    voice.folder = argv[3];
    if (const auto kind = large::RvcKind::read (bytesOf (voice.folder / "kind.txt")))
        voice.kind = *kind;
    else
        return error = "no voice in this folder", fail();
    if (std::string (argv[4]) != "-")
        voice.index = argv[4];
    voice.ear = argv[7];
    if (! readMono (argv[5], x, rate, error))
        return fail();
    const bool live = what == "live";
    std::map<std::string, std::string> named;
    for (int i = 9; i < argc; ++i)
        if (const std::string a = argv[i]; a.find ('=') != std::string::npos)
            named[a.substr (0, a.find ('='))] = a.substr (a.find ('=') + 1);
    const auto number = [&named] (const char* name, double usual) { return named.count (name) != 0 ? std::atof (named[name].c_str()) : usual; };
    if (named.count ("hear") != 0)
        voice.ear = named["hear"];
    const large::LargeNets::Setup setup { ZYGOTE_ORT_LIBRARY, argv[7], std::atoi (argv[8]), 4 };
    tools::AudioData out;
    out.sampleRate = voice.kind.rate();
    if (! live)
    {
        large::LargeNets nets (setup);
        large::RvcSettings s;
        s.semitones = number ("pitch", 0.0);
        s.index = number ("index", s.index);
        s.envelope = number ("envelope", s.envelope);
        s.protect = number ("protect", s.protect);
        s.ear = earOf (named.count ("ear") != 0 ? named["ear"] : "rmvpe");
        s.speaker = (int) number ("speaker", 0);
        s.autotune = number ("autotune", 0) > 0.5;
        s.strength = number ("strength", s.strength);
        s.proposed = number ("proposed", 0) > 0.5;
        s.wanted = number ("wanted", s.wanted);
        s.formants = named.count ("quefrency") + named.count ("timbre") > 0;
        s.quefrency = number ("quefrency", s.quefrency);
        s.timbre = number ("timbre", s.timbre);
        s.high = (large::HighNotes) (int) number ("high", 0);
        s.ceiling = number ("ceiling", s.ceiling);
        s.formula = number ("formula", 0) > 0.5;
        const auto t = std::chrono::steady_clock::now();
        if (! large::cleanUp (nets, (large::Cleanup) (int) number ("cleanup", 0), number ("db", 12.0), x, rate, nullptr, error) || ! large::convertWithRvc (nets.where(), voice, large::resampleAsSoxr (x, rate, 16000.0), s, y, nullptr, error))
            return fail();
        std::printf ("%.1f s of sound in %.1f s\n", (double) x.size() / rate, secondsSince (t));
        out.channels = { y };
        return tools::writeWavFloat32 (argv[6], out, error) ? 0 : fail();
    }
    auto talk = std::make_shared<large::RvcMoments::Talk>();
    talk->semitones = (float) number ("pitch", 0.0);
    talk->index = (float) number ("index", 0.0);
    talk->envelope = (float) number ("envelope", 1.0);
    talk->protect = (float) number ("protect", 0.33);
    talk->speaker = (int) number ("speaker", 0);
    talk->autotune = number ("autotune", 0) > 0.5;
    talk->strength = (float) number ("strength", 1.0);
    talk->proposed = number ("proposed", 0) > 0.5;
    talk->wanted = (float) number ("wanted", 155.0);
    talk->formants = named.count ("quefrency") + named.count ("timbre") > 0;
    talk->quefrency = (float) number ("quefrency", 1.0);
    talk->timbre = (float) number ("timbre", 1.0);
    talk->silence = (float) number ("silence", -60.0);
    talk->onlyVoice = number ("voice", 1) > 0.5;
    const large::RvcMoments::Size size { (int) number ("chunk", 5), (int) number ("ahead", 5), (int) number ("before", 250) };
    const auto began = std::chrono::steady_clock::now();
    const auto m = large::RvcMoments::open (setup, voice, earOf (named.count ("ear") != 0 ? named["ear"] : "fcpe"), size, talk, nullptr, error);
    if (m == nullptr)
        return fail();
    const double opened = secondsSince (began);
    x = large::resample (x, rate, 16000.0);
    const auto taken = (std::size_t) m->heardSamples (m->step()), all = taken + (std::size_t) m->heardSamples (m->reach());
    const auto length = x.size();
    x.resize (x.size() + all, 0.0f);
    std::vector<float> said ((std::size_t) m->step());
    std::vector<double> times;
    for (std::size_t at = 0; at + all <= x.size(); at += taken)
    {
        const auto t = std::chrono::steady_clock::now();
        if (! m->next (x.data() + at, said.data(), error))
            return fail();
        times.push_back (1000.0 * secondsSince (t));
        y.insert (y.end(), said.begin(), said.end());
        if (named.count ("clock") != 0) // at the pace of a real performance: a card that waits works more slowly
            std::this_thread::sleep_until (began + std::chrono::duration_cast<std::chrono::steady_clock::duration> (std::chrono::duration<double> (opened + (double) (at + taken) / 16000.0)));
    }
    y.resize ((std::size_t) ((double) length * voice.kind.rate() / 16000.0), 0.0f);
    std::sort (times.begin(), times.end());
    const auto& s = m->spent();
    const double each = 1000.0 / std::max (1, s.chunks);
    std::printf ("opened in %.1f s; %d chunks of %d ms: half of them under %.1f ms, 95 %% under %.1f, the slowest %.1f (ear %.1f, pitch %.1f, index %.1f, words %.1f, sound %.1f, rest %.1f)\n", opened, s.chunks, 10 * m->getSize().chunk,
                 times[times.size() / 2], times[times.size() * 95 / 100], times.back(), each * s.ear, each * s.pitch, each * s.index, each * s.words, each * s.sound, each * s.rest);
    out.channels = { y };
    return tools::writeWavFloat32 (argv[6], out, error) ? 0 : fail();
}

int main (int argc, char** argv)
{
    const std::string what = argc > 1 ? argv[1] : "";
    if (what == "analyse")
        return analyse (argc, argv);
    if (what == "convert")
        return convert (argc, argv);
    if (what == "listen")
        return listenTo (argc, argv);
    if (what == "clone")
        return clone (argc, argv);
    if (what == "mend")
        return mendFile (argc, argv);
    if (what == "surface")
        return surfaces (argc, argv);
    if (what == "perform")
        return perform (argc, argv);
    if (what == "latency")
        return latency (argc, argv);
    if (what == "cost")
        return cost (argc, argv);
    if (what == "tensors")
        return tensors (argc, argv);
    if (what == "install")
        return install (argc, argv);
    if (what == "graph")
        return graph (argc, argv);
    if (what == "large")
        return largeNets (argc, argv);
    if (what == "rvc")
        return rvcVoice (argc, argv);
    if (what == "live")
        return liveSpeed (argc, argv);
    if (what == "vocoders")
        return vocoders (argc, argv);
    if (what == "proof")
        return proof (argc, argv);
    if (what == "stream")
        return streamFile (argc, argv);
    if (what == "pace")
        return pace (argc, argv);
    if (what == "scribe")
        return scribeText (argc, argv);
    if (what == "natural")
        return naturalVoice (argc, argv);
    if (what == "cards")
    {
        for (const auto& c : large::Runtime::cards())
            std::printf ("%d: %s, %.1f GB\n", c.index, c.name.c_str(), (double) c.memory / (1 << 30));
        return 0;
    }
    std::fprintf (stderr, "usage: zvoice_lab analyse <list.txt> [threads] | convert <in.wav> <out.wav> [options] | clone <core.zvn> <jobs.txt> [threads]\n");
    return 2;
}
