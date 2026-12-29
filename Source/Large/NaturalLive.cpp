#include "Large/NaturalLive.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <future>
#include <numbers>

namespace zygote::large
{
namespace
{
constexpr double kRate = 44100.0, kFrame = 512.0 / kRate;
constexpr std::size_t kWords = Heard::kWords;
constexpr std::int64_t kHear = 480000, kStep = 320; // samples at 16 kHz that the ear hears at once, and for one of its values
/** Moments of the way from noise to the spectrogram at which the network has learnt to stop (ML/tools/teach_live.py). */
constexpr std::array<double, 5> kMoments { 0.0, 0.11, 0.11 + 0.89 * 2.0 / 7.0, 0.11 + 0.89 * 4.0 / 7.0, 1.0 };

const char* liveOf (bool mends) { return mends ? "live_restorer" : "live"; }

/** Another graph for the same weights: "live.24.12.card.onnx". The one that is told the voice has the name of the network alone. */
std::filesystem::path graphOf (const LargeNets::Setup& s, const char* name, const std::string& kind)
{
    const auto card = s.folder / (std::string (name) + "." + kind + ".card.onnx");
    std::error_code ec;
    return s.card >= 0 && std::filesystem::exists (card, ec) ? card : s.folder / (std::string (name) + "." + kind + ".onnx");
}

/** Adds up where the time goes. */
struct Clock
{
    std::chrono::steady_clock::time_point last = std::chrono::steady_clock::now();
    void to (double& sum)
    {
        const auto now = std::chrono::steady_clock::now();
        sum += std::chrono::duration<double> (now - last).count();
        last = now;
    }
};

template <typename T>
void keepLast (std::vector<T>& v, std::size_t n)
{
    if (v.size() > n)
        v.erase (v.begin(), v.end() - (std::ptrdiff_t) n);
}
} // namespace

namespace
{
constexpr double kFewDb = -2.5; // a row counts that is less than 25 dB under the loud ones: the logarithm of the power
double powerOf (const float* row)
{
    double sum = 0.0;
    for (std::size_t b = 0; b < LiveTone::kBands; ++b)
        sum += std::exp (2.0 * row[b]);
    return sum;
}
double loudOf (std::vector<float> v) // the quantile of 95 %
{
    std::sort (v.begin(), v.end());
    const double at = 0.95 * (double) (v.size() - 1);
    const auto i = (std::size_t) at;
    return v[i] + (at - (double) i) * (v[std::min (i + 1, v.size() - 1)] - v[i]);
}
} // namespace

void LiveTone::prepare (const std::vector<float>& look, double share)
{
    part = share;
    reset();
    std::vector<float> power;
    for (std::size_t i = 0; i + kBands <= look.size(); i += kBands)
        power.push_back ((float) powerOf (look.data() + i));
    if (power.empty())
    {
        part = 0.0;
        return;
    }
    const double least = loudOf (power) * std::pow (10.0, kFewDb);
    std::array<double, kBands> e {};
    double count = 0.0;
    for (std::size_t t = 0; t < power.size(); ++t)
        if (power[t] > least)
        {
            count += 1.0;
            for (std::size_t b = 0; b < kBands; ++b)
                e[b] += std::exp (2.0 * look[t * kBands + b]);
        }
    for (std::size_t b = 0; b < kBands; ++b)
        voice[b] = 10.0 * std::log10 (e[b] / std::max (1.0, count) + 1.0e-12);
}

void LiveTone::reset()
{
    seen = 0.0;
    sum.fill (0.0);
    last.clear();
}

void LiveTone::hear (const float* rows, int count)
{
    if (part <= 0.0)
        return;
    std::vector<float> now;
    for (int t = 0; t < count; ++t)
        now.push_back ((float) powerOf (rows + (std::ptrdiff_t) t * (std::ptrdiff_t) kBands));
    last.insert (last.end(), now.begin(), now.end());
    if (last.size() > 860)
        last.erase (last.begin(), last.end() - 860);
    const double least = loudOf (last) * std::pow (10.0, kFewDb), keep = std::exp (-count / 2600.0); // half a minute
    for (auto& s : sum)
        s *= keep;
    seen *= keep;
    for (int t = 0; t < count; ++t)
        if (now[(std::size_t) t] > least)
        {
            seen += 1.0;
            for (std::size_t b = 0; b < kBands; ++b)
                sum[b] += std::exp (2.0 * rows[(std::size_t) t * kBands + b]);
        }
}

std::array<float, LiveTone::kBands> LiveTone::gain (bool sings) const
{
    std::array<float, kBands> out {};
    if (part <= 0.0 || seen < 1.0)
        return out;
    const auto& hz = middlesForSound();
    const double top = *std::max_element (voice.begin(), voice.end());
    std::array<double, kBands> weight {}, apart {};
    double level = 0.0, whole = 0.0;
    for (std::size_t b = 0; b < kBands; ++b)
    {
        weight[b] = 1.0 / (1.0 + std::exp (-(voice[b] - top + 55.0) / 3.0)); // what lies 55 dB under the loudest band of the voice is no voice
        if (sings)
            weight[b] /= 1.0 + std::exp (-std::log ((700.0 + hz[b]) / 1700.0) / 0.08);
        const double own = 10.0 * std::log10 (sum[b] / seen + 1.0e-12), e = std::pow (10.0, own / 10.0);
        apart[b] = voice[b] - own;
        level += e * apart[b];
        whole += e;
    }
    level /= whole;
    constexpr int kFar = 7;
    std::array<double, 2 * kFar + 1> bell {};
    double area = 0.0;
    for (int k = -kFar; k <= kFar; ++k)
        area += bell[(std::size_t) (k + kFar)] = std::exp (-0.5 * (k / 2.5) * (k / 2.5));
    const double share = part * seen / (seen + 86.0); // half of it after a second of voice
    for (int b = 0; b < (int) kBands; ++b)
    {
        double s = 0.0, w = 0.0;
        for (int k = -kFar; k <= kFar; ++k)
        {
            const auto i = (std::size_t) std::clamp (b + k, 0, (int) kBands - 1);
            const double v = bell[(std::size_t) (k + kFar)] / area * weight[i];
            s += v * (apart[i] - level);
            w += v;
        }
        out[(std::size_t) b] = (float) (std::clamp (share * s / (w + 0.055) * weight[(std::size_t) b], -6.0, 6.0) * std::numbers::ln10 / 20.0);
    }
    return out;
}

bool NaturalMoments::isThere (const LargeNets& nets, bool mends)
{
    for (const char* n : { liveOf (mends), mends ? "restorer_guide" : "guide", mends ? "restorer_ear" : "whisper", "rmvpe", "campplus", "bigvgan" })
        if (! nets.has (n))
            return false;
    return true;
}

bool NaturalMoments::prove (const LargeNets::Setup& setup, bool mends, std::vector<float>& rows, std::string& error)
{
    const auto vowel = [] (double seconds, double hz, double colour) {
        std::vector<float> x ((std::size_t) (seconds * kRate));
        for (std::size_t i = 0; i < x.size(); ++i)
        {
            const double t = (double) i / kRate, p = 2.0 * std::numbers::pi * (hz * t + 0.04 * hz * std::sin (2.0 * std::numbers::pi * 0.7 * t));
            double sum = 0.0;
            for (int k = 1; k < 40; ++k)
                sum += std::sin (k * p) / k * std::exp (-std::pow ((k * hz - colour) / 900.0, 2.0));
            x[i] = (float) (0.2 * sum * (0.6 + 0.4 * std::sin (2.0 * std::numbers::pi * 1.9 * t)));
        }
        return x;
    };
    NaturalVoice voice;
    {
        LargeNets nets (setup);
        if (! NaturalVoice::make (nets, mends ? vowel (10.0, 120.0, 600.0) : vowel (10.0, 190.0, 1000.0), voice, nullptr, error, mends))
            return false;
    }
    const auto m = open (setup, voice, kSizes[1], mends, mends, std::make_shared<Talk>(), nullptr, error);
    if (m == nullptr)
        return false;
    constexpr int kChunks = 5;
    std::vector<float> noise ((std::size_t) ((kChunks + 2) * m->size.chunk * kBands)), out;
    for (std::size_t i = 0; i < noise.size(); ++i)
        noise[i] = (float) (std::numbers::sqrt2 * std::sin (12.9898 * (double) i + 78.233 * std::sin (0.37 * (double) i)));
    m->beginFrom (std::move (noise));
    const auto step = (std::size_t) m->step();
    auto x = vowel (1.6, 120.0, 600.0);
    x.resize (kChunks * step + (std::size_t) m->reach(), 0.0f);
    out.resize (kChunks * step);
    for (std::size_t at = 0; at < out.size(); at += step)
        if (! m->next (x.data() + at, out.data() + at, error))
            return false;
    rows = melForSound (out).rows;
    return true;
}

double NaturalMoments::apart (std::span<const float> a, std::span<const float> b)
{
    if (a.size() != b.size() || a.empty())
        return 1.0e9;
    double sum = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i)
        sum += std::isfinite (a[i]) ? std::abs (std::max (a[i], -8.0f) - std::max (b[i], -8.0f)) : 1.0e9;
    return 8.686 * sum / (double) a.size();
}

std::unique_ptr<NaturalMoments> NaturalMoments::open (const LargeNets::Setup& setup, const NaturalVoice& v, Size size, bool mends, bool ruined, std::shared_ptr<Talk> talk, const Progress& progress, std::string& error)
{
    std::unique_ptr<NaturalMoments> m (new NaturalMoments (setup, size, mends, std::move (talk)));
    const auto going = [&] (double p) { return ! progress || progress (p) || (error = "Stopped.", false); };
    m->room = v.room[0];
    m->reach_ = reachOf (v.heard.hz);
    {
        std::vector<float> hz;
        std::copy_if (v.heard.hz.begin(), v.heard.hz.end(), std::back_inserter (hz), [] (float f) { return f > 1.0f; });
        if (hz.size() > 5)
        {
            const auto middle = hz.begin() + (std::ptrdiff_t) (hz.size() / 2);
            std::nth_element (hz.begin(), middle, hz.end());
            m->usual = std::log2 ((double) *middle);
        }
    }
    const auto who = mends ? healedOf (v.who) : v.who;
    m->who.assign (who.begin(), who.end());
    const auto guide = mends ? "restorer_guide" : "guide";

    // The seconds of the voice that say most about all of it, as many rows as the network has learnt to be shown: a short one is told again.
    auto pieces = exampleFor (v.heard, v.heard, 0.0, kShown * kFrame + 0.1);
    auto e = cutOut (v.heard, pieces, kShown);
    if (e.look.frames < 40)
        return error = "The voice is too short.", nullptr;
    while (e.look.frames < kShown)
    {
        const auto once = e;
        const auto add = [] (auto& to, const auto& from) { to.insert (to.end(), from.begin(), from.end()); };
        add (e.words, once.words);
        add (e.hz, once.hz);
        add (e.look.rows, once.look.rows);
        add (e.seen, once.seen);
        e.look.frames += once.look.frames;
    }
    e.look.rows.resize ((std::size_t) kShown * (std::size_t) kBands);
    std::vector<float> words, notes, told;
    const auto last = (std::int64_t) (e.words.size() / kWords) - 1;
    for (int r = 0; r < kShown; ++r)
    {
        const auto k = std::clamp<std::int64_t> ((std::int64_t) (r * kFrame * 50.0 + 0.5), 0, last) * (std::int64_t) kWords;
        words.insert (words.end(), e.words.begin() + k, e.words.begin() + k + (std::int64_t) kWords);
        notes.push_back (noteAt (e.hz, r, 0.0, 0.0));
    }
    m->guide = m->nets.open (guide, { { "frames", kShown } }, error);
    if (m->guide == nullptr || ! m->readGuide (words, notes, told, error) || ! going (0.15))
        return nullptr;
    m->guide = m->nets.open (guide, { { "frames", kReads } }, error);
    if (m->guide == nullptr)
        return nullptr;

    // The network is told the voice once.
    {
        const auto first = m->nets.open (liveOf (mends), {}, error);
        if (first == nullptr)
            return nullptr;
        const auto width = first->width ("seen");
        std::vector<float> seen ((std::size_t) ((kShown + 4) * width), 0.0f);
        if (! mends)
            std::copy_n (e.seen.begin(), std::min (e.seen.size(), (std::size_t) (kShown * width)), seen.begin() + 2 * width);
        const std::int64_t n = kShown;
        std::vector<Array> y;
        if (! first->run ({ { { 1, n, kBands }, std::vector<float> ((std::size_t) (n * kBands), 0.0f) }, { { 1, n, kBands }, e.look.rows }, { { 1, n, (std::int64_t) kWords }, told }, { { 1, 192 }, m->who }, { { 1, 1 }, { 1.0f } }, { { 1, n + 4, width }, std::move (seen) } },
                          { 1, 2 * kLayers, false }, m->voice, y, error))
            return nullptr;
    }
    if (! going (0.35))
        return nullptr;
    const std::string kind = std::to_string (size.chunk) + "." + std::to_string (size.ahead);
    if ((m->walker = m->nets.open (graphOf (setup, liveOf (mends), kind), {}, error)) == nullptr || ! going (0.5) || ! m->openEar (ruined || mends, error) || ! going (0.65)
        || (m->pitch = m->nets.open ("rmvpe", { { "frames", kNote } }, error)) == nullptr || ! going (0.75)
        || ! m->openVocoder (error) || ! going (0.9))
        return nullptr;
    m->slower.prepare (kRate, 16000.0);
    m->reset();
    // Three seconds before it counts. The first time a card plans and uploads; and what the network does to the colour of a voice is told by the voice itself, said anew by it, so that the first word has the right one.
    m->tone.prepare (v.heard.look.rows, mends ? 0.0 : 0.8);
    m->rehearsing = true;
    auto own = resample ({ v.heard.slow.begin(), v.heard.slow.begin() + (std::ptrdiff_t) std::min<std::size_t> (v.heard.slow.size(), 16000 * 4) }, 16000.0, kRate);
    std::vector<float> out ((std::size_t) m->step());
    own.resize ((std::size_t) (3.4 * kRate) + out.size() + (std::size_t) m->reach(), 0.0f);
    for (std::size_t at = 0; at + out.size() + (std::size_t) m->reach() <= own.size(); at += out.size())
        if (! m->next (own.data() + at, out.data(), error) || ! m->settle (error) || ! going (0.9 + 0.1 * (double) at / (double) own.size()))
            return nullptr;
    m->rehearsing = false;
    m->rehearsed = m->tone;
    m->reset();
    m->talk->moved = 0.0f;
    return going (1.0) ? std::move (m) : nullptr;
}

void NaturalMoments::reset()
{
    if (telling.valid())
        telling.wait();
    telling = {};
    noteHz.clear();
    noteSure.clear();
    notesFirst = 0;
    earlier = nothingYet;
    earlierFilled = 0;
    toEar.reset();
    earSound.clear();
    known.clear();
    earSoundAt = knownAt = 0;
    loudest.clear();
    memory = voice;
    finished.clear();
    filled = 0;
    rumble = {};
    slower.reset();
    heardWords.reset();
    took = {};
    for (auto* v : { &sound, &slow, &noise, &tail, &made })
        v->clear();
    soundAt = slowAt = row = 0;
    look.assign ((std::size_t) (kSings * kBands), std::log (1.0e-5f));
    dice.seed (1);
    normal.reset();
    his.clear();
    if (! rehearsing)
        tone = rehearsed;
    settled = false;
    octaves = 0;
    chosen = false;
    moved = 0.0;
    followed = 0;
    material.reset();
}

float NaturalMoments::Rumble::next (float x) noexcept
{
    // Butterworth of the third order: one pole alone, two together with Q = 1 (evenOut).
    static const double w = std::tan (3.141592653589793 * 45.0 / kRate), one = 1.0 / (1.0 + w), two = 1.0 / (1.0 + w + w * w);
    const double u = one * (x - a - (w - 1.0) * b);
    a = x;
    b = u;
    const double z = two * (u - 2.0 * c1 + c2 - 2.0 * (w * w - 1.0) * d1 - (1.0 - w + w * w) * d2);
    c2 = c1;
    c1 = u;
    d2 = std::abs (d1) < 1.0e-30 ? 0.0 : d1;
    d1 = z;
    return (float) z;
}

double NaturalMoments::evening() const
{
    std::vector<double> loud;
    for (std::size_t i = 0; i + 882 <= sound.size(); i += 882)
    {
        double e = 0.0;
        for (std::size_t j = i; j < i + 882; ++j)
            e += (double) sound[j] * sound[j];
        loud.push_back (e / 882.0);
    }
    if (loud.empty())
        return 1.0;
    const auto at = loud.begin() + (std::ptrdiff_t) (0.95 * (double) (loud.size() - 1));
    std::nth_element (loud.begin(), at, loud.end());
    const double was = 10.0 * std::log10 (*at + 1.0e-12);
    return was > -75.0 ? std::pow (10.0, std::min (40.0, -20.0 - was) / 20.0) : 1.0;
}

NaturalMoments::Shift NaturalMoments::toVoice (const std::vector<float>& rows, std::int64_t start, std::int64_t pause)
{
    if (rehearsing)
        return {};
    constexpr double kEnough = 8.0; // seconds of voice
    constexpr std::size_t kFirst = 4; // rows of voice for a first guess
    const auto key = talk->key.load (std::memory_order_relaxed);
    if (const bool met = talk->his[0].load (std::memory_order_acquire) > 0.0f; met != settled)
    {
        his.clear();
        if (met) // an earlier session has told
            for (const auto& v : talk->his)
                his.push_back (v.load (std::memory_order_relaxed));
        material.reset (met, met && talk->sings.load (std::memory_order_relaxed));
        settled = met;
    }
    for (const auto hz : rows)
    {
        material.add (hz);
        if (! settled && hz > 1.0f)
            his.push_back (hz);
    }
    if (! settled && (double) his.size() * kFrame >= kEnough)
    {
        auto v = his;
        std::sort (v.begin(), v.end());
        his.clear();
        for (std::size_t i = 0; i < talk->his.size(); ++i)
            his.push_back (v[i * (v.size() - 1) / (talk->his.size() - 1)]);
        for (std::size_t i = his.size(); i-- > 0;)
            talk->his[i].store (his[i], std::memory_order_release);
        settled = true;
    }
    const bool speaks = key == Key::Speech || (key == Key::Auto && material.speaking());
    talk->sings.store (key == Key::Song || (key != Key::Speech && material.singing()), std::memory_order_relaxed);
    double goal = 0.0;
    bool atOnce = true; // nothing has been said in another key yet
    if (! mends && key != Key::Kept)
    {
        goal = moved;
        if (his.size() >= kFirst && (! speaks || usual > 0.0))
        {
            if (speaks)
            {
                auto v = his;
                const auto middle = v.begin() + (std::ptrdiff_t) (v.size() / 2);
                std::nth_element (v.begin(), middle, v.end());
                goal = std::clamp (usual - std::log2 ((double) *middle), -2.0, 2.0);
            }
            else
                goal = octaves = octavesFor (his, reach_, chosen ? &octaves : nullptr, kFirst);
            atOnce = ! chosen;
            chosen = true;
        }
    }
    Shift s { moved, moved, start };
    if (atOnce)
        s.before = moved = goal;
    else if (const double apart = goal - moved; apart != 0.0)
    {
        // What he has said so far tells his usual pitch better and better: 1.2 semitones in every pause at the most. If the guess was far off, or it is another octave, all at once.
        const bool far = ! speaks || std::abs (apart) >= 0.4;
        if (pause >= 0)
        {
            moved += far ? apart : std::clamp (apart, -0.1, 0.1);
            s.turn = pause;
        }
        else if (far && speaks) // that cannot wait; a note that is held can
            moved = goal;
    }
    const double own = talk->semitones.load (std::memory_order_relaxed) / 12.0;
    s.before += own;
    s.now = moved + own;
    talk->moved.store ((float) (12.0 * s.now), std::memory_order_relaxed);
    return s;
}

bool NaturalMoments::readGuide (const std::vector<float>& words, const std::vector<float>& notes, std::vector<float>& told, std::string& error)
{
    const auto n = (std::int64_t) notes.size();
    std::vector<Array> y;
    if (! guide->run ({ { { 1, n, (std::int64_t) kWords }, words }, { { 1, n }, notes } }, y, error))
        return false;
    if (y.empty() || y[0].data.size() != words.size())
        return error = "The guide answers in another shape.", false;
    told = std::move (y[0].data);
    return true;
}

std::vector<float> NaturalMoments::see (std::int64_t end, float even) const
{
    // Two rows more on both sides, nothing where nobody has heard anything yet.
    const std::int64_t n = size.chunk + size.ahead, width = walker->width ("seen"), from = std::max<std::int64_t> (0, end - (mends ? n + 2 : (std::int64_t) kSees));
    std::vector<float> seen ((std::size_t) ((n + 4) * width), 0.0f), rows;
    if (mends)
    {
        const auto first = std::max<std::int64_t> (0, from * kHop - soundAt - 4 * kHop) / kHop * kHop;
        std::vector<float> x (sound.begin() + (std::ptrdiff_t) first, sound.end());
        for (auto& v : x)
            v *= even;
        rows = melForSound (x).rows;
        for (auto& v : rows)
            v = (v + 5.0f) / 3.0f;
    }
    else
        rows = mouthOf ({ slow.begin() + (std::ptrdiff_t) std::clamp<std::int64_t> (std::llround ((double) from * kFrame * 16000.0) - slowAt, 0, (std::int64_t) slow.size()), slow.end() }, (int) (end - from), (int) n + 2);
    const auto count = std::min<std::int64_t> ((std::int64_t) rows.size() / width, n + 2);
    std::copy (rows.end() - (std::ptrdiff_t) (count * width), rows.end(), seen.begin() + (std::ptrdiff_t) ((n + 2 - count) * width));
    return seen;
}

bool NaturalMoments::openVocoder (std::string& error)
{
    // For short pieces there is a graph that reckons with 16 bits: nearly twice as fast, and 27 to 34 dB of difference under the sound. For pieces of six seconds cards give nonsense with it, so files never use it.
    const std::vector<std::pair<std::string, std::int64_t>> rows { { "frames", kSings + size.chunk + std::min (size.ahead, kSung) } };
    const auto quicker = nets.where().folder / "bigvgan.live.card.onnx";
    std::error_code ec;
    vocoder = nets.where().card >= 0 && std::filesystem::exists (quicker, ec) ? nets.open (quicker, rows, error) : nets.open ("bigvgan", rows, error);
    return vocoder != nullptr;
}

bool NaturalMoments::openEar (bool ruined, std::string& error)
{
    const auto name = ruined ? "quick_restorer" : "quick";
    if (! nets.has (name))
        return (ear = nets.open (ruined ? "restorer_ear" : "whisper", {}, error)) != nullptr;
    // The longer chunk has the graph with the plain name. Of the sound ahead a sixth of a row is lost on the way to the other sampling rate.
    const auto other = graphOf (nets.where(), name, std::to_string (size.chunk * kValues / kRows + (size.ahead * kHop - 160) * kValues / (kRows * kHop)));
    std::error_code ec;
    if ((quick = std::filesystem::exists (other, ec) ? nets.open (other, {}, error) : nets.open (name, {}, error)) == nullptr)
        return false;
    for (std::size_t i = 0; i < 24; ++i)
        if (nothingYet.push_back (quick->blank (3 + i, error)); nothingYet.back() == nullptr)
            return false;
    toEar.prepare (kRate, kRate * kValues * 320.0 / (kRows * kHop));
    return true;
}

bool NaturalMoments::hearQuickly (std::int64_t end, std::vector<float>& said, std::string& error)
{
    const int c = size.chunk * kValues / kRows, n = (int) (quick->width ("look") - 3) / 2;
    const auto at = row * kValues / kRows; // its first new value
    const auto from = std::max<std::int64_t> (0, at - 3) * 320, to = (at + n) * 320;
    if (to > earSoundAt + (std::int64_t) earSound.size() || from < earSoundAt)
        return error = "The quick ear is late.", false;
    float loud = 0.0f;
    auto bands = bandsUpTo ({ earSound.begin() + (std::ptrdiff_t) (from - earSoundAt), earSound.begin() + (std::ptrdiff_t) (to - earSoundAt) }, 2 * n + 3, loud);
    std::erase_if (loudest, [at] (const auto& l) { return l.first <= at - kPlaces; });
    loudest.emplace_back (at, loud);
    float top = -4.0f; // what is taken for the loudest moment as long as nothing louder has been heard
    for (const auto& l : loudest)
        top = std::max (top, l.second);
    bandsHeld (bands, top);
    std::vector<Array> y, in { { { 1, 80, bands.frames }, std::vector<float> (bands.rows.size()) }, { { 1, 1 }, { (float) (at % kPlaces) } }, { { 1, 1 }, { (float) earlierFilled } } };
    for (std::size_t t = 0; t < (std::size_t) bands.frames; ++t)
        for (std::size_t b = 0; b < 80; ++b)
            in[0].data[b * (std::size_t) bands.frames + t] = bands.rows[t * 80 + b];
    if (! quick->run (in, { 1, 24, true }, earlier, y, error))
        return false;
    if (y[0].data.size() != (std::size_t) n * kWords)
        return error = "The quick ear answers in another shape.", false;
    earlierFilled = std::min (kAgo, earlierFilled + c);
    // What it says of the chunk is finished; what it says of the values after it is only for now.
    for (auto r = end - kReads; r < end; ++r)
    {
        const auto v = std::clamp<std::int64_t> ((2 * std::max<std::int64_t> (0, r) * kValues + kRows) / (2 * kRows), knownAt, at + n - 1);
        const float* w = v < at ? known.data() + (std::ptrdiff_t) (v - knownAt) * (std::ptrdiff_t) kWords : y[0].data.data() + (std::ptrdiff_t) (v - at) * (std::ptrdiff_t) kWords;
        said.insert (said.end(), w, w + kWords);
    }
    known.insert (known.end(), y[0].data.begin(), y[0].data.begin() + (std::ptrdiff_t) c * (std::ptrdiff_t) kWords);
    if (const auto over = (std::int64_t) (known.size() / kWords) - 400; over > 0)
    {
        known.erase (known.begin(), known.begin() + (std::ptrdiff_t) over * (std::ptrdiff_t) kWords);
        knownAt += over;
    }
    return true;
}

bool NaturalMoments::hearAnew (std::int64_t end, std::vector<float>& said, std::string& error)
{
    const auto have = slowAt + (std::int64_t) slow.size(), from = std::max<std::int64_t> (0, (have - kHear + kStep - 1) / kStep * kStep);
    const auto mel = heardWords.next ({ slow.begin() + (std::ptrdiff_t) (from - slowAt), slow.end() }, from);
    std::vector<Array> y, in { { { 1, 80, 3000 }, std::vector<float> (80 * 3000) } };
    for (std::size_t t = 0; t < 3000; ++t)
        for (std::size_t b = 0; b < 80; ++b)
            in[0].data[b * 3000 + t] = mel.rows[t * 80 + b];
    if (! ear->run (in, y, error))
        return false;
    const auto& words = y[0].data;
    if (words.size() != 1500 * kWords)
        return error = "Whisper answers in another shape.", false;
    const auto last = std::clamp<std::int64_t> ((have - from) / kStep, 0, 1499);
    for (auto r = end - kReads; r < end; ++r)
    {
        const auto k = std::clamp<std::int64_t> ((std::int64_t) (((double) std::max<std::int64_t> (0, r) * kFrame - (double) from / 16000.0) * 50.0 + 0.5), 0, last) * (std::int64_t) kWords;
        said.insert (said.end(), words.begin() + k, words.begin() + k + (std::int64_t) kWords);
    }
    return true;
}

bool NaturalMoments::listen (std::int64_t end, std::vector<float>& told, std::vector<float>& seen, std::string& error)
{
    const std::int64_t n = size.chunk + size.ahead;
    Clock clock;
    const auto even = (float) evening();
    auto seeing = std::async (std::launch::async, [this, end, even] { return see (end, even); }); // beside the networks, which work on the card
    // What is said.
    std::vector<float> said, sung;
    if (quick != nullptr ? ! hearQuickly (end, said, error) : ! hearAnew (end, said, error))
        return false;
    clock.to (took.words);
    // How high.
    const std::int64_t length = (kNote - 1) * 160, have = slowAt + (std::int64_t) slow.size(), noteFrom = std::max<std::int64_t> (0, (have - length + 159) / 160 * 160), first = noteFrom / 160;
    std::vector<float> notes (slow.begin() + (std::ptrdiff_t) (noteFrom - slowAt), slow.end());
    notes.resize ((std::size_t) length, 0.0f);
    for (auto& v : notes)
        v *= even;
    const auto high = melForPitch (notes);
    Array p { { 1, high.bands, kNote }, std::vector<float> ((std::size_t) (high.bands * kNote), 0.0f) };
    for (int t = 0; t < std::min (kNote, high.frames); ++t)
        for (int b = 0; b < high.bands; ++b)
            p.data[(std::size_t) (b * kNote + t)] = high.rows[(std::size_t) (t * high.bands + b)];
    std::vector<Array> y;
    if (! pitch->run ({ p }, y, error))
        return false;
    {
        // What it says now takes the place of what it has said before, but not where it knows too little of what was.
        auto hints = LargeNets::hintsOf (y[0].data, kNote);
        hints.resize ((std::size_t) std::min<std::int64_t> ((std::int64_t) hints.size(), (have - noteFrom) / 160 + 1));
        const auto until = notesFirst + (std::int64_t) noteHz.size(), from = noteHz.empty() ? first : std::min (std::max (first + kNoteEdge, notesFirst), until);
        if (noteHz.empty())
            notesFirst = first;
        noteHz.resize ((std::size_t) (from - notesFirst));
        noteSure.resize (noteHz.size());
        for (auto k = (std::size_t) (from - first); k < hints.size(); ++k)
        {
            noteHz.push_back (hints[k].hz);
            noteSure.push_back (hints[k].sure);
        }
        if (const auto over = (std::int64_t) noteHz.size() - kNotes; over > 0)
        {
            noteHz.erase (noteHz.begin(), noteHz.begin() + (std::ptrdiff_t) over);
            noteSure.erase (noteSure.begin(), noteSure.begin() + (std::ptrdiff_t) over);
            notesFirst += over;
        }
    }
    const double notesAt = (double) notesFirst / 100.0 / kFrame; // in rows
    std::vector<float> fresh;
    const auto pitchAt = [&] (std::int64_t r) { return noteHz[(std::size_t) std::clamp<std::int64_t> (std::llround (((double) r + 0.5 - notesAt) * kFrame * 100.0), 0, (std::int64_t) noteHz.size() - 1)]; };
    for (; followed < end; ++followed)
        fresh.push_back (pitchAt (followed));
    for (auto r = end - n; r < end; ++r)
        talk->course[(std::size_t) (r % (std::int64_t) talk->course.size())].store (pitchAt (r), std::memory_order_relaxed);
    constexpr int kPause = 3; // rows without a voice
    std::int64_t pause = -1;
    int quiet = 0;
    for (auto r = end - n - kPause + 1; r < end - size.ahead && pause < 0; ++r) // in what is finished this time; the rows ahead come round again
    {
        quiet = r >= 0 && pitchAt (r) > 1.0f ? 0 : quiet + 1;
        if (quiet >= kPause)
            pause = r + 1;
    }
    const auto moves = toVoice (fresh, end - n, pause);
    auto hz = noteHz;
    if (! mends && talk->sings.load (std::memory_order_relaxed)) // no pitch where it is not certain: breaths are not sung
    {
        std::vector<float> x (slow.begin() + (std::ptrdiff_t) std::max<std::int64_t> (0, notesFirst * 160 - slowAt), slow.end());
        x.resize (hz.size() * 160, 0.0f);
        hz = bridgedOf (sungOf (hz, noteSure), x);
    }
    clock.to (took.notes);
    // The guide reads both.
    for (auto r = end - kReads; r < end; ++r)
        sung.push_back (r < 0 ? 1.0f : noteAt (hz, (double) r - notesAt, 0.0, r < moves.turn ? moves.before : moves.now));
    if (! readGuide (said, sung, told, error))
        return false;
    told.erase (told.begin(), told.end() - (std::ptrdiff_t) ((std::size_t) n * kWords));
    clock.to (took.guide);
    seen = seeing.get();
    clock.to (took.seen);
    return true;
}

bool NaturalMoments::next (const float* heard, float* said, std::string& error)
{
    if (! settle (error)) // unless somebody has done it already
        return false;
    const auto n = (std::size_t) (size.chunk + size.ahead), chunk = (std::size_t) size.chunk, bands = (std::size_t) kBands;
    // Only the end of what is heard is new.
    const float *fresh = heard + (row == 0 ? 0 : reach()), *stop = heard + step() + reach();
    clean.clear();
    for (; fresh != stop; ++fresh)
        clean.push_back (rumble.next (*fresh));
    sound.insert (sound.end(), clean.begin(), clean.end());
    slower.add (clean.data(), clean.size(), slow);
    if (quick != nullptr)
        toEar.add (clean.data(), clean.size(), earSound);
    const auto drop = [] (std::vector<float>& v, std::int64_t& at, std::int64_t most, std::int64_t grid) {
        if (const auto over = ((std::int64_t) v.size() - most) / grid * grid; over > 0)
        {
            v.erase (v.begin(), v.begin() + (std::ptrdiff_t) over);
            at += over;
        }
    };
    drop (sound, soundAt, 12 * 44100, kHop); // everything but the ear needs ten seconds at the most
    drop (slow, slowAt, 31 * 16000, kStep);
    drop (earSound, earSoundAt, 2 * 16000, kStep);
    const auto end = row + (std::int64_t) n;

    std::vector<float> told, seen;
    if (! listen (end, told, seen, error))
        return false;
    Clock clock;
    while (noise.size() < n * bands)
        noise.push_back (normal (dice));
    // From noise to the spectrogram. The rows ahead begin at the same noise when their turn comes.
    std::vector<float> x (noise.begin(), noise.begin() + (std::ptrdiff_t) (n * bands));
    const std::vector<std::int64_t> wide { 1, (std::int64_t) n, kBands }, deep { 1, (std::int64_t) n, (std::int64_t) kWords };
    std::vector<Array> given { { wide, x }, { wide, std::vector<float> (x.size(), 0.0f) }, { deep, std::move (told) }, { { 1, 192 }, who }, { { 1, 1 }, { 0.0f } }, { { 1, (std::int64_t) n + 4, walker->width ("seen") }, std::move (seen) }, { { 1, 1 }, { (float) filled } } }, y;
    for (std::size_t i = 0; i + 1 < kMoments.size(); ++i)
    {
        given[0].data = x;
        given[4].data[0] = (float) kMoments[i];
        if (! walker->run (given, { 1, 0, true }, memory, y, error))
            return false;
        const auto by = (float) (kMoments[i + 1] - kMoments[i]);
        for (std::size_t k = 0; k < x.size(); ++k)
            x[k] += by * y[0].data[k];
    }
    noise.erase (noise.begin(), noise.begin() + (std::ptrdiff_t) (chunk * bands));
    std::fill (given[0].data.begin(), given[0].data.end(), 0.0f);
    std::copy_n (x.begin(), chunk * bands, given[1].data.begin());
    given[4].data[0] = 1.0f;
    finished = std::move (given); // for settle()
    clock.to (took.walk);

    // The voice's own colour; the network remembers what it has said, not what is sung.
    tone.hear (x.data(), size.chunk);
    const auto colour = tone.gain (talk->sings.load (std::memory_order_relaxed));
    for (std::size_t i = 0; i < x.size(); ++i)
        x[i] += colour[i % bands];

    // The sound of the chunk and of one row more, over which it passes into the next one.
    const int rows = kSings + size.chunk + std::min (size.ahead, kSung);
    Array mel { { 1, kBands, rows }, std::vector<float> ((std::size_t) rows * bands) };
    std::vector<float> all (look);
    all.insert (all.end(), x.begin(), x.begin() + (std::ptrdiff_t) ((std::size_t) (rows - kSings) * bands));
    for (std::size_t t = 0; t < (std::size_t) rows; ++t)
        for (std::size_t b = 0; b < bands; ++b)
            mel.data[b * (std::size_t) rows + t] = all[t * bands + b];
    if (! vocoder->run ({ mel }, y, error))
        return false;
    if (y[0].data.size() != (std::size_t) (rows * kHop))
        return error = "BigVGAN answers in another shape.", false;
    look.insert (look.end(), x.begin(), x.begin() + (std::ptrdiff_t) (chunk * bands));
    keepLast (look, (std::size_t) kSings * bands);
    const float* sung = y[0].data.data() + (std::ptrdiff_t) kSings * kHop;
    std::copy_n (sung, step(), said);
    for (std::size_t i = 0; i < tail.size(); ++i)
    {
        const auto w = (float) std::pow (std::sin (0.5 * std::numbers::pi * (double) i / (double) (tail.size() - 1)), 2.0);
        said[i] = tail[i] * (1.0f - w) + said[i] * w;
    }
    tail.assign (sung + step(), sung + step() + kHop);
    row += size.chunk;
    clock.to (took.sound);
    telling = std::async (std::launch::async, [this] { return tell (untold); });
    after (said);
    clock.to (took.after);
    ++took.chunks;
    return true;
}

bool NaturalMoments::settle (std::string& error)
{
    if (telling.valid() && ! telling.get())
        return error = untold, false;
    return true;
}

bool NaturalMoments::tell (std::string& error)
{
    Clock clock;
    std::vector<Array> y;
    const bool good = walker->run (finished, { 1, 2 * kLayers, true }, memory, y, error);
    finished.clear();
    filled = std::min (kPast, filled + size.chunk);
    clock.to (took.settle);
    return good;
}

void NaturalMoments::after (float* said)
{
    made.insert (made.end(), said, said + step());
    keepLast (made, 3 * 44100);
    const auto end = (std::size_t) (row * kHop - soundAt), n = std::min (made.size(), end);
    if (n < 4096)
        return;
    const std::vector<float> he (sound.begin() + (std::ptrdiff_t) (end - n), sound.begin() + (std::ptrdiff_t) end);
    std::vector<float> y (made.end() - (std::ptrdiff_t) n, made.end());
    swell (he, y, talk->expression.load (std::memory_order_relaxed), talk->sings.load (std::memory_order_relaxed) ? 0.025 : 0.08, true);
    hush (he, y, room);
    clicks (he, y, (std::size_t) step());
    std::copy (y.end() - step(), y.end(), said);
}
} // namespace zygote::large
