// cleanLightly() follows libavfilter/af_afftdn.c of FFmpeg, Copyright (c) 2018 The FFmpeg Project, LGPL 2.1 or later, used here under the GPL 3 as that licence allows (its section 3).
// cleanSpeech() follows libDF of DeepFilterNet, Copyright (c) 2021 Hendrik Schroeter, MIT or Apache 2.0.
#include "Large/Rvc/Cleanup.h"

#include "DSP/Core/Fft.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <numbers>

namespace zygote::large
{
namespace
{
constexpr double kPi = std::numbers::pi;

double limited (double gain, double limit)
{
    if (gain > 1.0)
        return (limit * gain - 1.0) / (limit + gain - 2.0);
    if (gain < 1.0)
        return (limit * gain - 2.0 * gain + 1.0) / (limit - gain);
    return 1.0;
}
} // namespace

void cleanLightly (std::vector<float>& x, double decibels)
{
    // As Applio calls it: afftdn=nr=<decibels>:nf=-50:tn=1:gs=8. A white noise whose level is followed where a spectrum is flat, and gains that are smoothed over 17 lines.
    constexpr int kStep = 600, kWindow = 1800, kSize = 2048, kLines = kSize / 2 + 1, kSmooth = 8;
    constexpr double kRate = 48000.0, kScale = 8388608.0, kTenth = std::numbers::ln10 * 0.1, kMultiplier = 1.25;
    voice::RealFft fft;
    fft.prepare (kSize);
    std::vector<int> band ((std::size_t) kLines);
    for (int i = 0; i < kLines; ++i)
    {
        const double hz = 0.5 * i * kRate / kSize, d = hz / 7500.0;
        band[(std::size_t) i] = (int) std::lrint (kMultiplier * (13.0 * std::atan (7.6e-4 * hz) + 3.5 * std::atan (d * d)));
    }
    const int bands = band.back() + 1;
    const auto B = (std::size_t) bands;
    std::vector<double> spread, excited (B, 0.0), wide (B, 0.0), share (B), window ((std::size_t) kWindow), alpha (B, 0.0), beta (B, 0.0);
    const double down = std::pow (0.1, 2.5 / kMultiplier), up = std::pow (0.1, 1.0 / kMultiplier);
    for (int m = 0; m < bands; ++m)
        for (int n = 0; n < bands; ++n)
            spread.push_back (n < m ? std::pow (up, m - n) : n > m ? std::pow (down, n - m) : 1.0);
    for (const int b : band)
        excited[(std::size_t) b] += 1.0;
    for (std::size_t m = 0; m < B; ++m)
        for (std::size_t n = 0; n < B; ++n)
            wide[m] += spread[m * B + n] * excited[n];
    for (int i = 0; i < bands; ++i)
    {
        const double v = i < std::lrint (12.0 * kMultiplier) ? std::pow (0.1, 1.45 + 0.1 * i / kMultiplier) : std::pow (0.1, 2.5 - 0.2 * (i / kMultiplier - 14.0));
        share[(std::size_t) i] = std::clamp (v, std::pow (0.1, 2.5), std::pow (0.1, 1.0));
    }
    for (std::size_t i = 0; i < B; ++i)
        for (std::size_t k = 0; k < B; ++k)
            spread[i * B + k] *= share[i] / wide[i];
    for (int i = 0, j = 0; i < kLines; ++i)
        if (band[(std::size_t) i] > j)
        {
            const double hz = (i - 1) * kRate / kSize, fall = std::min (0.008 + 2.2 / hz, 0.03);
            alpha[(std::size_t) j] = std::exp (-(double) kStep / kRate / fall);
            beta[(std::size_t) j] = 1.0 - alpha[(std::size_t) j];
            j = band[(std::size_t) i];
        }
    double weight = 0.0;
    for (int i = 0; i < kWindow; ++i)
    {
        const double s = std::sin (i * kPi / kWindow), w = std::sqrt (8.0 / (9.0 * kSize)) * s * s;
        window[(std::size_t) i] = w;
        weight += w * w;
    }
    const double floor = 281474976710656.0 * std::exp (-23.025558369790467) * 0.5 * weight, most = std::exp (decibels * 0.5 * kTenth);
    double noise = -50.0, level = 0.0, least = 0.0;
    const auto tell = [&] {
        level = std::max (floor * std::exp ((100.0 + noise) * kTenth), 1.0);
        least = level / (most * most);
    };
    tell();

    const std::size_t n = x.size();
    x.resize (n + kWindow + kStep, 0.0f);
    std::vector<float> piece ((std::size_t) kSize), re ((std::size_t) kLines), im ((std::size_t) kLines), out (x.size() + kSize, 0.0f);
    std::vector<double> before ((std::size_t) kLines, 0.0), clean ((std::size_t) kLines), loud ((std::size_t) kLines), gain ((std::size_t) kLines), smooth, earlier (B, 0.0), now (B), all (B);
    earlier = wide; // what the measuring of the bands has left there
    const auto windows = x.size() / kStep;
    for (std::size_t t = 0; t < windows; ++t)
    {
        const auto start = (std::ptrdiff_t) ((t + 1) * kStep) - kWindow;
        std::fill (piece.begin(), piece.end(), 0.0f);
        for (std::ptrdiff_t i = std::max<std::ptrdiff_t> (0, -start); i < kWindow; ++i)
            piece[(std::size_t) i] = (float) (window[(std::size_t) i] * x[(std::size_t) (start + i)] * kScale);
        fft.forward (piece.data(), re.data(), im.data());
        const double ratio = t == 0 ? 1.0 : 0.5;
        for (std::size_t i = 0; i < loud.size(); ++i)
        {
            loud[i] = std::hypot ((double) re[i], (double) im[i]);
            const double power = loud[i] * loud[i], over = power / level, known = ratio * before[i] + (1.0 - ratio) * std::max (over - 1.0, 0.0), g = known / (1.0 + known);
            before[i] = over * g * g;
            clean[i] = power * g * g;
            gain[i] = g;
        }
        // A flat spectrum is noise: its level is followed.
        double sum = 0.0, logs = 0.0;
        int count = 0;
        for (const double v : loud)
            if (v > floor)
            {
                logs += std::log (v);
                sum += v;
                ++count;
            }
        const double mean = sum / std::max (count, 1);
        if (std::exp (logs / std::max (count, 1)) / mean > 0.8)
        {
            double farthest = 0.0;
            for (const double v : loud)
                farthest = std::max (farthest, std::abs (v - mean));
            noise = 0.1 * std::clamp (10.0 * std::log10 (mean) - 100.0 + farthest / mean, -90.0, -20.0) + 0.9 * noise;
            tell();
        }
        std::fill (now.begin(), now.end(), 0.0);
        for (std::size_t i = 0; i < clean.size(); ++i)
            now[(std::size_t) band[i]] += clean[i];
        for (std::size_t b = 0; b < B; ++b)
            earlier[b] = now[b] = std::max (now[b], alpha[b] * now[b] + beta[b] * earlier[b]);
        for (std::size_t j = 0; j < B; ++j)
        {
            all[j] = 0.0;
            for (std::size_t k = 0; k < B; ++k)
                all[j] += spread[j * B + k] * now[k];
        }
        for (std::size_t i = 0; i < gain.size(); ++i)
        {
            const double masked = all[(std::size_t) band[i]];
            gain[i] = masked > level ? 1.0 : limited (gain[i], masked > least ? std::sqrt (level / masked) : most);
        }
        smooth = gain;
        for (std::size_t i = kSmooth; i + kSmooth < gain.size(); ++i)
        {
            double top = 0.0, bottom = 0.0;
            for (std::size_t j = i - kSmooth; j <= i + kSmooth; ++j)
            {
                const double d = 1.0 - std::abs (gain[j] - gain[i]);
                top += gain[j] * d;
                bottom += d;
            }
            smooth[i] = top / bottom;
        }
        for (std::size_t i = 0; i < smooth.size(); ++i)
        {
            re[i] = (float) (re[i] * smooth[i]);
            im[i] = (float) (im[i] * smooth[i]);
        }
        fft.inverse (re.data(), im.data(), piece.data());
        for (std::ptrdiff_t i = std::max<std::ptrdiff_t> (0, -start); i < kWindow; ++i)
            out[(std::size_t) (start + i)] += (float) (window[(std::size_t) i] * piece[(std::size_t) i] * (kSize / kScale));
    }
    x.assign (out.begin(), out.begin() + (std::ptrdiff_t) n);
}

bool hasSpeechCleaner (const LargeNets& nets)
{
    std::error_code ec;
    for (const char* f : { "enc.onnx", "erb_dec.onnx", "df_dec.onnx" })
        if (! std::filesystem::exists (nets.where().folder / kSpeechCleaner / f, ec))
            return false;
    return true;
}

bool cleanSpeech (LargeNets& given, std::vector<float>& x, const Progress& progress, std::string& error)
{
    constexpr int kSize = 960, kHop = 480, kLines = kSize / 2 + 1, kBands = 32, kDeep = 96, kOrder = 5, kAhead = 2;
    constexpr float kForget = 0.99f;
    using Complex = std::complex<float>;
    auto setup = given.where();
    setup.card = -1; // half a second of work for half a minute of sound: not worth the way to a card
    LargeNets nets (setup);
    const auto open = [&] (const char* f) { return nets.open (setup.folder / kSpeechCleaner / f, {}, error); };
    if (! hasSpeechCleaner (nets))
        return error = "DeepFilterNet3 is not installed.", false;
    const auto hear = open ("enc.onnx"), mask = open ("erb_dec.onnx"), deep = open ("df_dec.onnx");
    if (hear == nullptr || mask == nullptr || deep == nullptr)
        return false;

    // Its 32 bands: even steps of the ERB scale, at least two lines each.
    std::array<int, (std::size_t) kBands> width {};
    {
        const auto to = [] (float hz) { return 9.265f * std::log1p (hz / (24.7f * 9.265f)); };
        const auto back = [] (float e) { return 24.7f * 9.265f * (std::exp (e / 9.265f) - 1.0f); };
        const float step = to (24000.0f) / kBands;
        int last = 0, over = 0, sum = 0;
        for (int i = 1; i <= kBands; ++i)
        {
            const int line = (int) std::lround (back ((float) i * step) / 50.0f);
            int n = line - last - over;
            over = n < 2 ? 2 - n : 0;
            n = std::max (n, 2);
            width[(std::size_t) (i - 1)] = n;
            last = line;
            sum += n;
        }
        width.back() += kLines - sum;
    }
    voice::RealFft fft;
    fft.prepare (kSize);
    std::vector<float> window ((std::size_t) kSize), piece ((std::size_t) kSize), re ((std::size_t) kLines), im ((std::size_t) kLines);
    for (int i = 0; i < kSize; ++i)
    {
        const double s = std::sin (0.5 * kPi * (i + 0.5) / (kSize / 2));
        window[(std::size_t) i] = (float) std::sin (0.5 * kPi * s * s);
    }

    // Spectra and what the networks read of them. Six silent hundredths of a second and more are left out: there it sleeps.
    const std::size_t n = x.size();
    x.resize ((n / kHop + 1 + kAhead + 10) * kHop, 0.0f);
    const auto hops = x.size() / kHop;
    std::vector<std::size_t> awake;
    std::vector<Complex> spectra;
    std::vector<float> bands, lines, held ((std::size_t) kHop, 0.0f);
    std::array<float, (std::size_t) kBands> usual {};
    std::array<float, (std::size_t) kDeep> size {};
    for (int b = 0; b < kBands; ++b)
        usual[(std::size_t) b] = -60.0f - 30.0f * (float) b / (kBands - 1);
    for (int f = 0; f < kDeep; ++f)
        size[(std::size_t) f] = 0.001f + (0.0001f - 0.001f) * (float) f / (kDeep - 1);
    int silent = 0;
    for (std::size_t t = 0; t < hops; ++t)
    {
        const float* s = x.data() + t * kHop;
        double power = 0.0;
        for (int i = 0; i < kHop; ++i)
            power += (double) s[i] * s[i];
        silent = power / kHop < 1.0e-7 ? silent + 1 : 0;
        if (silent > 5)
            continue;
        awake.push_back (t);
        for (std::size_t i = 0; i < (std::size_t) kHop; ++i)
        {
            piece[i] = held[i] * window[i];
            piece[i + kHop] = s[i] * window[i + kHop];
        }
        std::copy_n (s, kHop, held.begin());
        fft.forward (piece.data(), re.data(), im.data());
        const auto at = spectra.size();
        for (std::size_t k = 0; k < re.size(); ++k)
            spectra.emplace_back (re[k] / kSize, im[k] / kSize);
        std::size_t line = 0;
        for (std::size_t b = 0; b < usual.size(); ++b)
        {
            float sum = 0.0f;
            for (int i = 0; i < width[b]; ++i, ++line)
                sum += std::norm (spectra[at + line]) / (float) width[b];
            const float db = 10.0f * std::log10 (sum + 1.0e-10f);
            usual[b] = db * (1.0f - kForget) + usual[b] * kForget;
            bands.push_back ((db - usual[b]) / 40.0f);
        }
        for (std::size_t f = 0; f < size.size(); ++f)
        {
            const auto v = spectra[at + f];
            size[f] = std::abs (v) * (1.0f - kForget) + size[f] * kForget;
            lines.push_back (v.real() / std::sqrt (size[f]));
            lines.push_back (v.imag() / std::sqrt (size[f]));
        }
    }

    // Half a minute at a time; three seconds before it are only there for the memory of the networks. What they say at one moment is meant for the one two moments ago.
    const auto count = awake.size();
    std::vector<Complex> made (spectra.size());
    constexpr std::size_t kPiece = 3000, kWarm = 300;
    for (std::size_t from = 0; from < count; from += kPiece)
    {
        const auto first = from > kWarm ? from - kWarm : 0, last = std::min (count, from + kPiece + (std::size_t) kAhead);
        const auto T = (std::int64_t) (last - first);
        std::vector<Array> in { { { 1, 1, T, kBands }, { bands.begin() + (std::ptrdiff_t) (first * kBands), bands.begin() + (std::ptrdiff_t) (last * kBands) } }, { { 1, 2, T, kDeep }, std::vector<float> ((std::size_t) (2 * T * kDeep)) } }, e, m, d;
        for (std::size_t t = 0; t < (std::size_t) T; ++t)
            for (std::size_t f = 0; f < (std::size_t) kDeep; ++f)
                for (std::size_t c = 0; c < 2; ++c)
                    in[1].data[(c * (std::size_t) T + t) * kDeep + f] = lines[((first + t) * kDeep + f) * 2 + c];
        if (! hear->run (in, e, error) || e.size() < 7 || ! mask->run ({ e[4], e[3], e[2], e[1], e[0] }, m, error) || ! deep->run ({ e[4], e[5] }, d, error))
            return error = error.empty() ? "DeepFilterNet3 answers in another shape." : error, false;
        if (m.empty() || m[0].data.size() != (std::size_t) (T * kBands) || d.empty() || d[0].data.size() != (std::size_t) (T * kDeep * kOrder * 2))
            return error = "DeepFilterNet3 answers in another shape.", false;
        for (auto t = from; t < std::min (count, from + kPiece); ++t)
        {
            const auto k = t + kAhead;
            if (k >= last)
                break; // the end of the silence behind the recording
            std::size_t line = 0;
            for (std::size_t b = 0; b < width.size(); ++b)
                for (int i = 0; i < width[b]; ++i, ++line)
                    made[t * kLines + line] = spectra[t * kLines + line] * m[0].data[(k - first) * kBands + b];
            for (std::size_t f = 0; f < (std::size_t) kDeep; ++f)
            {
                Complex sum {};
                const float* c = d[0].data.data() + ((k - first) * kDeep + f) * kOrder * 2;
                for (int o = 0; o < kOrder; ++o)
                    if (const auto at = (std::ptrdiff_t) t - kAhead + o; at >= 0 && at < (std::ptrdiff_t) count)
                        sum += spectra[(std::size_t) at * kLines + f] * Complex (c[2 * o], c[2 * o + 1]);
                made[t * kLines + f] = sum;
            }
        }
        if (progress && ! progress (std::min (1.0, (double) (from + kPiece) / (double) count)))
            return error = "Stopped.", false;
    }

    // Back into sound. The window that was heard with one hop begins one hop earlier.
    std::vector<float> out (x.size(), 0.0f), rest ((std::size_t) kHop, 0.0f);
    for (std::size_t t = 0; t < count; ++t)
    {
        for (std::size_t k = 0; k < re.size(); ++k)
        {
            re[k] = made[t * kLines + k].real();
            im[k] = made[t * kLines + k].imag();
        }
        fft.inverse (re.data(), im.data(), piece.data());
        for (std::size_t i = 0; i < (std::size_t) kHop; ++i)
        {
            const float y = piece[i] * window[i] * kSize + rest[i];
            rest[i] = piece[i + kHop] * window[i + kHop] * kSize;
            if (awake[t] > 0)
                out[(awake[t] - 1) * kHop + i] = y;
        }
    }
    x.assign (out.begin(), out.begin() + (std::ptrdiff_t) n);
    return true;
}

bool cleanUp (LargeNets& nets, Cleanup how, double decibels, std::vector<float>& x, double rate, const Progress& progress, std::string& error)
{
    if (how == Cleanup::Off || std::none_of (x.begin(), x.end(), [] (float v) { return v != 0.0f; }))
        return true;
    decibels = std::clamp (decibels, 1.0, 30.0);
    const auto n = x.size();
    auto y = resample (x, rate, 48000.0, true);
    if (how == Cleanup::Light)
        cleanLightly (y, decibels);
    else
    {
        const auto noisy = y;
        if (! cleanSpeech (nets, y, progress, error))
            return false;
        const auto keep = (float) std::pow (10.0, -decibels / 20.0); // so much of the original always stays
        for (std::size_t i = 0; i < y.size(); ++i)
            y[i] = noisy[i] * keep + y[i] * (1.0f - keep);
    }
    x = resample (y, 48000.0, rate, true);
    x.resize (n, 0.0f);
    return true;
}
} // namespace zygote::large
