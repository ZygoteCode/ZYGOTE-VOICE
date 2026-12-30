#include "Large/Rvc/RvcLive.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <numbers>
#include <numeric>

namespace zygote::large
{
namespace
{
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

/** The newest n of what goes on for ever. */
template <typename T>
void push (std::vector<T>& v, const T* x, std::size_t n)
{
    v.erase (v.begin(), v.begin() + (std::ptrdiff_t) std::min (n, v.size()));
    v.insert (v.end(), x, x + n);
}
} // namespace

RvcMoments::RvcMoments (const LargeNets::Setup& s, const RvcVoice& v, PitchEar e, Size z, std::shared_ptr<Talk> t) : nets (s), voice (v), which (e), size (z), talk (std::move (t))
{
    hop = voice.kind.hop();
    // An odd number: then the ear, which listens every twenty milliseconds, comes as near to the end as it can.
    window = (size.before + std::max (size.chunk, 10) + size.ahead) | 1;
}

std::unique_ptr<RvcMoments> RvcMoments::open (const LargeNets::Setup& setup, const RvcVoice& voice, PitchEar ear, Size size, std::shared_ptr<Talk> talk, const Progress& progress, std::string& error)
{
    const auto going = [&] (double p) { return ! progress || progress (p) || (error = "Stopped.", false); };
    size.chunk = std::clamp (size.chunk, 1, 273);
    size.ahead = std::clamp (size.ahead, 1, 50);
    size.before = std::clamp (size.before, 10, 500);
    std::unique_ptr<RvcMoments> m (new RvcMoments (setup, voice, ear, size, std::move (talk)));
    if (! voice.kind.isKnown() || ! RvcNets::isThere (voice))
        return error = "This voice is not whole. Add it again.", nullptr;
    if (! voice.index.empty() && (m->index = RvcIndex::read (voice.index, voice.kind.width(), error)) == nullptr)
        return nullptr;
    if (! going (0.05) || (m->ear = m->own.openEar ((std::int64_t) m->window * kHop, true, error)) == nullptr || ! going (0.45) || (m->words = m->own.openWords (m->window, true, error)) == nullptr || ! going (0.6))
        return nullptr;
    if (! m->setChunk (size.chunk, error) || ! going (0.85))
        return nullptr;
    // A moment for itself: the first time a card plans and uploads.
    m->reset();
    bool good = true;
    double took_ = 0.0;
    for (int k = 0; k < 4 && good; ++k)
        good = m->rehearse (took_, error);
    m->reset();
    return good && going (1.0) ? std::move (m) : nullptr;
}

bool RvcMoments::rehearse (double& seconds, std::string& error)
{
    std::vector<float> some ((std::size_t) (size.chunk + size.ahead) * kHop), out ((std::size_t) step());
    for (std::size_t i = 0; i < some.size(); ++i)
        some[i] = (float) (0.1 * std::sin (0.05 * (double) i));
    rehearsing = true;
    const auto began = std::chrono::steady_clock::now();
    const bool good = next (some.data(), out.data(), error);
    seconds = std::chrono::duration<double> (std::chrono::steady_clock::now() - began).count();
    rehearsing = false;
    return good;
}

bool RvcMoments::setChunk (int frames, std::string& error)
{
    if (sound != nullptr && frames == size.chunk)
        return true;
    size.chunk = std::clamp (frames, 1, std::max (1, window - size.ahead - 10));
    sound.reset();
    if ((sound = own.openSound (all(), true, error)) == nullptr)
        return false;
    if (voice.kind.pitch() && (pitch == nullptr || which == PitchEar::Crepe)) // only this one works more when more is new
    {
        pitch.reset();
        if ((pitch = LivePitch::open (nets, which, std::min (kNote, window), size.chunk, error)) == nullptr)
            return false;
    }
    swing.prepare (voice.kind.make == RvcKind::Make::Mrf ? RvcSource::Kind::Harmonics : voice.kind.make == RvcKind::Make::Refine ? RvcSource::Kind::Gliding : RvcSource::Kind::Sine, voice.kind.rate(), hop);
    reset();
    return true;
}

void RvcMoments::reset()
{
    first = true;
    speaking = keyed = met = false;
    known = quiet = 0;
    row = 0;
    rumble.reset();
    vad.reset();
    loudness.reset();
    if (pitch != nullptr)
        pitch->reset();
    const auto w = (std::size_t) window;
    clean.assign ((w + 8) * kHop, 0.0f);
    heardAs.assign (w * kHop, 0.0f);
    hz.assign (w, 0.0);
    powers.assign (w, 0.0);
    const auto a = (std::size_t) all(), k = (std::size_t) swing.rows();
    dice = Dice();
    latent.assign (a * kInner, 0.0f);
    dice.fill (latent.data(), latent.size(), 0.66666f);
    grain.assign (k * (std::size_t) (size.chunk + size.ahead) * (std::size_t) hop, 0.0f);
    dice.fill (grain.data(), grain.size());
    swung.assign (k * (std::size_t) (kTold * hop), 0.0f);
    dice.fill (swung.data(), swung.size(), 0.1f / 3.0f);
    if (voice.kind.make == RvcKind::Make::Refine)
    {
        std::size_t n = 1, g = 0;
        for (const int u : voice.kind.rates())
        {
            n *= (std::size_t) u;
            grains[g].assign ((std::size_t) RvcNets::kGrainRows * (n * a + (std::size_t) RvcNets::kGrainMore), 0.0f);
            dice.fill (grains[g].data(), grains[g].size());
            ++g;
        }
    }
    before = phase = key = 0.0;
    lately.clear();
    tail.clear();
    took = {};
}

/** Rows of noise that lie side by side in time move on by `frames`: every row loses its oldest numbers and gets new ones. */
void RvcMoments::newNoise (int frames)
{
    const auto on = [this] (std::vector<float>& v, std::size_t rows, std::size_t fresh, float scale) {
        const auto wide = v.size() / rows;
        for (std::size_t r = 0; r < rows; ++r)
        {
            float* x = v.data() + r * wide;
            std::copy (x + fresh, x + wide, x);
            dice.fill (x + wide - fresh, fresh, scale);
        }
    };
    const auto n = (std::size_t) frames;
    on (latent, kInner, n, 0.66666f);
    on (grain, (std::size_t) swing.rows(), n * (std::size_t) hop, 1.0f);
    if (voice.kind.make == RvcKind::Make::Refine)
    {
        std::size_t each = 1, g = 0;
        for (const int u : voice.kind.rates())
            on (grains[g++], (std::size_t) RvcNets::kGrainRows, n * (each *= (std::size_t) u), 1.0f);
    }
}

void RvcMoments::hearNew (const float* x, int frames)
{
    const auto n = (std::size_t) frames * kHop;
    std::vector<float> fresh (n);
    for (std::size_t i = 0; i < n; ++i)
        fresh[i] = rumble.next (x[i]);
    // A long pause does not push out what was said before it: of its middle as much goes as is new.
    if (quiet > kPause + size.ahead + frames)
    {
        const auto drop = [this, frames] (auto& v, std::size_t each) {
            const auto place = v.end() - (std::ptrdiff_t) ((std::size_t) (size.ahead + 10 + frames) * each);
            v.erase (place, place + (std::ptrdiff_t) ((std::size_t) frames * each));
            v.insert (v.begin(), (std::size_t) frames * each, {});
        };
        drop (clean, kHop);
        drop (heardAs, kHop);
        drop (hz, 1);
        drop (powers, 1);
        known -= std::min (known, frames);
    }
    push (clean, fresh.data(), n);
    const double quefrency = talk->quefrency.load (std::memory_order_relaxed), timbre = talk->timbre.load (std::memory_order_relaxed);
    if (talk->formants.load (std::memory_order_relaxed) && ! FormantShift::isNeutral (quefrency, timbre))
    {
        // The last sixth of a second is worked out again with every chunk: at its end the spectra are not whole yet.
        std::vector<float> bent;
        const int again = (int) std::min (heardAs.size(), n + 2 * (std::size_t) FormantShift::kSize);
        shift.end (clean, again, quefrency, timbre, bent);
        push (heardAs, fresh.data(), n);
        std::copy (bent.begin(), bent.end(), heardAs.end() - (std::ptrdiff_t) bent.size());
    }
    else
        push (heardAs, fresh.data(), n);
    const std::vector<double> nothing ((std::size_t) frames, 0.0);
    push (hz, nothing.data(), nothing.size());
    std::vector<double> p;
    for (int t = 0; t < frames; ++t)
    {
        double sum = 0.0;
        for (int i = 0; i < kHop; ++i)
            sum += (double) x[t * kHop + i] * x[t * kHop + i];
        p.push_back (sum / kHop);
    }
    push (powers, p.data(), p.size());
    known = std::min (window, known + frames);
}

bool RvcMoments::somebodySpeaks (int fresh)
{
    const auto n = (std::size_t) fresh * kHop;
    const std::vector<float> last (heardAs.end() - (std::ptrdiff_t) n, heardAs.end());
    double sum = 0.0;
    for (const float v : last)
        sum += (double) v * v;
    const bool loud = std::sqrt (sum / (double) n) >= std::pow (10.0, talk->silence.load (std::memory_order_relaxed) / 20.0);
    const bool voiceOnly = talk->onlyVoice.load (std::memory_order_relaxed);
    const bool somebody = ! voiceOnly || vad.isSpeech (last.data(), (int) n); // it listens all the time, for it learns what the room sounds like
    quiet = (loud && somebody) || rehearsing ? 0 : quiet + fresh;
    met = met || quiet == 0;
    return met && quiet < size.chunk + size.ahead + kHang;
}

/** Proposed Pitch: whole semitones from his usual pitch to the wanted one. It is decided after a tenth of a second of voice, and then only changes where he is silent for a moment, and only by more than one. */
void RvcMoments::follow()
{
    if (! talk->proposed.load (std::memory_order_relaxed))
    {
        key = 0.0;
        keyed = false;
        return;
    }
    if (lately.size() < 10)
        return;
    auto v = lately;
    const auto middle = v.begin() + (std::ptrdiff_t) (v.size() / 2);
    std::nth_element (v.begin(), middle, v.end());
    const double fit = std::clamp (std::nearbyint (12.0 * std::log2 ((double) talk->wanted.load (std::memory_order_relaxed) / *middle)), -12.0, 12.0);
    if (! keyed || (before <= 0.0 && std::abs (fit - key) > 1.0))
        key = fit;
    keyed = true;
}

double RvcMoments::sung (double f) const
{
    if (f <= 0.0)
        return 0.0;
    if (talk->autotune.load (std::memory_order_relaxed))
        f += (nearestNote (f) - f) * talk->strength.load (std::memory_order_relaxed);
    return f * std::exp2 ((talk->semitones.load (std::memory_order_relaxed) + key) / 12.0);
}

bool RvcMoments::next (const float* x, float* said, std::string& error)
{
    Clock clock;
    const int c = size.chunk, H = size.ahead, fresh = first ? c + H : c;
    const auto out = (std::size_t) step();
    hearNew (first ? x : x + (std::ptrdiff_t) H * kHop, fresh);
    first = false;
    const bool open = somebodySpeaks (fresh);
    ++took.chunks;
    if (! open)
    {
        // What has been begun dies away, and then there is silence. The networks rest.
        std::fill_n (said, out, 0.0f);
        const auto n = std::min (out, tail.size());
        for (std::size_t i = 0; i < n; ++i)
            said[i] = tail[i] * (float) (1.0 - (i + 1.0) / (double) n);
        tail.clear();
        speaking = false;
        before = 0.0;
        newNoise (c);
        for (int t = 0; t < c; ++t, ++row)
        {
            loudness.process (powers[(std::size_t) (window - c - H + t)], said + (std::ptrdiff_t) t * hop, hop, talk->envelope.load (std::memory_order_relaxed));
            talk->course[(std::size_t) row % talk->course.size()].store (0.0f, std::memory_order_relaxed);
        }
        clock.to (took.rest);
        return true;
    }

    // What nobody has said yet is what was said, there and back again: silence there would make the ear, whose norm goes over all that it hears, hear something else than words.
    const auto W = (std::size_t) window, K = (std::size_t) known;
    const auto mirrored = [this, W, K] (std::size_t t) { // frame of the window -> frame that is heard there
        if (t >= W - K)
            return t;
        const auto back = (W - K - 1 - t) % (2 * K);
        return W - K + (back < K ? back : 2 * K - 1 - back);
    };
    auto listen = heardAs;
    if (K < W)
        for (std::size_t i = 0; i < (W - K) * kHop; ++i)
        {
            const auto back = ((W - K) * kHop - 1 - i) % (2 * K * kHop), k = back < K * kHop ? back : 2 * K * kHop - 1 - back;
            listen[i] = heardAs[(W - K) * kHop + k];
        }

    // 1. The pitch of the last half second. What has come out keeps its own; what lies ahead is found again next time.
    const auto& kind = voice.kind;
    if (pitch != nullptr)
    {
        std::vector<double> found;
        const int P = pitch->frames();
        std::vector<float> note;
        if ((std::size_t) P <= W)
            note.assign (listen.end() - (std::ptrdiff_t) P * kHop, listen.end());
        else
        {
            note.assign ((std::size_t) P * kHop - listen.size(), 0.0f);
            note.insert (note.end(), listen.begin(), listen.end());
        }
        if (! pitch->hear (note, found, error))
            return false;
        for (int t = LivePitch::kEdge; t < P; ++t)
            if (const auto at = (std::ptrdiff_t) W - P + t; at >= (std::ptrdiff_t) (W - K))
                hz[(std::size_t) at] = found[(std::size_t) t];
    }
    clock.to (took.pitch);
    const auto S = W - (std::size_t) (c + H); // the first frame that comes out
    follow();

    // 2. What is said, near to the sounds of the index where it counts.
    std::vector<float> rows;
    if (! own.hear (*ear, listen, rows, error))
        return false;
    clock.to (took.ear);
    const auto width = (std::size_t) kind.width(), heard = rows.size() / width;
    const auto kept = rows;
    if (const float share = rehearsing ? 0.5f : talk->index.load (std::memory_order_relaxed); index != nullptr && share > 0.0f)
        if (const auto from = std::min (heard, (S - (std::size_t) kTold) / 2); from < heard)
            index->leanAll (rows.data() + from * width, (int) (heard - from), share);
    clock.to (took.index);
    std::vector<double> f (W);
    for (std::size_t t = 0; t < W; ++t)
        f[t] = sung (hz[mirrored (t)]);
    const float protect = talk->protect.load (std::memory_order_relaxed);
    std::vector<Array> in { { { 1, window, (std::int64_t) width }, std::vector<float> (W * width) } }, told;
    for (std::size_t t = 0; t < W; ++t)
    {
        const auto k = std::min (t / 2, heard - 1) * width;
        const float share = kind.pitch() && protect < 0.5f && f[t] < 1.0 ? protect : 1.0f;
        for (std::size_t i = 0; i < width; ++i)
            in[0].data[t * width + i] = kept[k + i] + share * (rows[k + i] - kept[k + i]);
    }
    if (kind.pitch())
    {
        in.push_back ({ { 1, window }, std::vector<float> (W) });
        std::transform (f.begin(), f.end(), in[1].data.begin(), stepOf);
    }
    if (! words->run (in, told, error))
        return false;
    if (told.empty() || told[0].data.size() != 2 * (std::size_t) kInner * W)
        return error = "The voice answers in another shape.", false;
    clock.to (took.words);

    // 3. The voice says it: the frames that come out, those ahead, and a few that have come out already, for its ear.
    if (const int wanted = talk->speaker.load (std::memory_order_relaxed); wanted != whose)
    {
        if (! own.who (wanted, who, error))
            return false;
        whose = wanted;
    }
    const auto N = (std::size_t) all();
    std::vector<Array> given { { { 1, kInner, (std::int64_t) N }, std::vector<float> ((std::size_t) kInner * N) }, { { 1, 256 }, who } }, answer;
    for (std::size_t i = 0; i < (std::size_t) kInner; ++i)
        for (std::size_t t = 0; t < N; ++t)
        {
            const float mean = told[0].data[i * W + W - N + t], spread = told[0].data[((std::size_t) kInner + i) * W + W - N + t];
            given[0].data[i * N + t] = mean + std::exp (spread) * latent[i * N + t];
        }
    const auto rows_ = (std::size_t) swing.rows(), each = (std::size_t) hop, past = (std::size_t) kTold * each, now = (std::size_t) c * each, later = (std::size_t) H * each;
    if (kind.pitch())
    {
        const auto partOf = [&] (std::size_t from, std::size_t n) {
            std::vector<float> g (rows_ * n);
            for (std::size_t r = 0; r < rows_; ++r)
                std::copy_n (grain.begin() + (std::ptrdiff_t) (r * (now + later) + from), n, g.begin() + (std::ptrdiff_t) (r * n));
            return g;
        };
        std::vector<float> a, b;
        swing.make (f.data() + S, c, before, f[S + (std::size_t) c], partOf (0, now).data(), phase, a);
        double on = phase;
        swing.make (f.data() + S + c, H, f[S + (std::size_t) c - 1], f[W - 1], partOf (now, later).data(), on, b);
        std::vector<float> source (rows_ * (past + now + later));
        for (std::size_t r = 0; r < rows_; ++r)
        {
            float* to = source.data() + r * (past + now + later);
            float* old = swung.data() + r * past;
            std::copy_n (old, past, to);
            std::copy_n (a.data() + r * now, now, to + past);
            std::copy_n (b.data() + r * later, later, to + past + now);
            std::copy_n (to + now, past, old); // what has been said by the next time
        }
        given.push_back ({ { 1, (std::int64_t) rows_, (std::int64_t) (past + now + later) }, std::move (source) });
    }
    if (kind.make == RvcKind::Make::Refine)
        for (const auto& g : grains)
            given.push_back ({ { 1, RvcNets::kGrainRows, (std::int64_t) (g.size() / (std::size_t) RvcNets::kGrainRows) }, g });
    if (! sound->run (given, answer, error))
        return false;
    if (answer.empty() || answer[0].data.size() != N * each)
        return error = "The voice answers in another shape.", false;
    clock.to (took.sound);

    // 4. Into the last chunk, which has said something about these frames already: both sines run together, so nothing has to be searched for.
    float* y = answer[0].data.data() + past;
    for (std::size_t i = 0; i < now + later; ++i)
        y[i] = std::isfinite (y[i]) ? std::clamp (y[i], -1.0f, 1.0f) : 0.0f;
    const auto join = std::min ({ (std::size_t) kJoin * each, now, later });
    for (std::size_t i = 0; i < join; ++i)
    {
        const double u = std::sin (0.5 * std::numbers::pi * (i + 0.5) / (double) join), w = u * u;
        y[i] = (float) (w * y[i] + (1.0 - w) * (speaking && i < tail.size() ? tail[i] : 0.0f));
    }
    std::copy_n (y, out, said);
    tail.assign (y + now, y + now + later);
    speaking = true;
    const float envelope = talk->envelope.load (std::memory_order_relaxed);
    for (int t = 0; t < c; ++t, ++row)
    {
        loudness.process (powers[S + (std::size_t) t], said + (std::ptrdiff_t) t * hop, hop, envelope);
        const double his = hz[S + (std::size_t) t];
        talk->course[(std::size_t) row % talk->course.size()].store ((float) his, std::memory_order_relaxed);
        if (his > 0.0)
            lately.push_back (his);
    }
    if (lately.size() > 1000)
        lately.erase (lately.begin(), lately.end() - 1000);
    talk->moved.store (talk->semitones.load (std::memory_order_relaxed) + (float) key, std::memory_order_relaxed);
    before = f[S + (std::size_t) c - 1];
    newNoise (c);
    clock.to (took.rest);
    return true;
}
} // namespace zygote::large
