#include "DSP/Neural/CoreNet.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace zygote::voice
{
BandCosines::BandCosines() noexcept
{
    for (int k = 0; k < kBands; ++k)
        for (int b = 0; b < kBands; ++b)
        {
            const auto c = (float) (std::sqrt ((k == 0 ? 1.0 : 2.0) / kBands) * std::cos (3.14159265358979323846 * k * (b + 0.5) / kBands));
            there[(std::size_t) (k * kBands + b)] = c;
            back[(std::size_t) (b * kBands + k)] = c;
        }
}

const BandCosines& bandCosines() noexcept
{
    static const BandCosines table;
    return table;
}

std::shared_ptr<const CoreNet> CoreNet::read (const void* data, std::size_t size, std::string& error, bool exact)
{
    WeightFile f;
    if (! f.read (data, size, error))
        return nullptr;
    auto n = std::make_shared<CoreNet>();
    try
    {
        const auto& j = n->description = f.description();
        if (j.find ("\"kind\": \"core\"") == std::string::npos)
            throw std::runtime_error ("This network has another purpose.");
        const int d = n->width = numberOf (j, "width"), m = n->featureCount = numberOf (j, "features"), v = n->voiceWidth = numberOf (j, "voice");
        const int id = numberOf (j, "identity_width"), wide = numberOf (j, "wide", 3);
        const auto ahead = listOf (j, "ahead");
        if (d < 8 || d > 4096 || m < 8 || m > 1024 || v < 8 || v > 1024 || id < 8 || id > 4096 || wide < 1 || wide > 8 || ahead.empty() || ahead.size() > 64)
            throw std::runtime_error ("The network has another structure than this version knows.");
        n->content.load (f, kContent, d);
        n->performanceIn.load (f, kPerformance, 64);
        n->performanceOut.load (f, 64, d);
        for (const int a : ahead)
        {
            if (a < 0 || a > 3)
                throw std::runtime_error ("The network has another structure than this version knows.");
            n->blocks.emplace_back().load (f, d, 7, a, v, wide * d);
            n->lookahead += a;
        }
        n->gain = f.take ((std::size_t) d);
        n->features.load (f, d, m);
        n->base.load (f, m, kEnvelope);
        if (n->base.weight.empty()) // voices are fitted to these very numbers
            throw std::runtime_error ("The network has another structure than this version knows.");
        for (auto& part : n->hold)
            for (auto& h : part)
            {
                h = f.take ((std::size_t) m + 1);
                for (auto& x : h)
                    x = std::exp (x);
            }
        n->enter.load (f, kEnvelope + kPerformance + kContent, id);
        for (int i = 0; i < 3; ++i)
            n->identityBlocks.emplace_back().load (f, id, 5, 2, 0, wide * id);
        n->look.load (f, id, 4);
        n->leave.load (f, 8 * id, v);
        if (auto& e = n->finish; (e.taps = numberOf (j, "taps", 0)) != 0)
        {
            const int amount = numberOf (j, "memory_amount", 0), reach = numberOf (j, "memory_reach", 9000); // thousandths
            if (e.taps < 1 || e.taps > kLongestFilter || amount < 0 || amount > 1000000 || reach < 100 || reach > 1000000)
                throw std::runtime_error ("The network has another structure than this version knows.");
            for (auto& t : e.bands)
                t = f.take ((std::size_t) (kBands * kBands));
            for (auto& t : e.time)
                t = f.take ((std::size_t) (kBands * e.taps));
            e.amount = 0.001f * (float) amount;
            e.reach = 0.001f * (float) reach;
            if (const int bands = numberOf (j, "surface", 0); bands != 0)
            {
                if (bands != kSurface)
                    throw std::runtime_error ("The network has another structure than this version knows.");
                e.surface = f.take ((std::size_t) ((m + 1) * kSurface));
            }
        }

        // The training environment worked out some frames; here they have to come out the same.
        const int frames = numberOf (j, "check_frames");
        if (frames > 0)
        {
            const auto in = f.take ((std::size_t) (frames * (kContent + kPerformance))), voice = f.take ((std::size_t) v), want = f.take ((std::size_t) (frames * m));
            const auto check = [&] (std::shared_ptr<const CoreNet> net, double& worst) {
                CoreStream s;
                s.prepare (net);
                const auto steering = net->steer (voice.data());
                std::vector<float> got ((std::size_t) m);
                CoreInput x;
                double error2 = 0.0, power = 1.0e-20;
                for (int t = 0; t < frames + net->lookahead; ++t)
                {
                    if (t < frames)
                    {
                        const float* row = in.data() + t * (kContent + kPerformance);
                        std::copy_n (row, kContent, x.content.begin());
                        std::copy_n (row + kContent, kPerformance, x.performance.begin());
                    }
                    const int at = s.push (t < frames ? &x : nullptr, steering, got.data());
                    if (at >= 0)
                        for (int i = 0; i < m; ++i)
                        {
                            const double w = want[(std::size_t) (at * m + i)], d2 = got[(std::size_t) i] - w;
                            worst = std::max (worst, std::abs (d2));
                            error2 += d2 * d2;
                            power += w * w;
                        }
                }
                return std::sqrt (error2 / power);
            };
            double worst = 0.0;
            (void) check (n, worst);
            if (! (worst < 2.0e-2))
                throw std::runtime_error ("The network does not compute here what it did in training.");
            if (! exact)
            {
                auto small = std::make_shared<CoreNet> (*n);
                small->content.compact();
                small->performanceOut.compact();
                small->features.compact();
                for (auto& b : small->blocks)
                    b.compact();
                if (check (small, worst) < 0.08) // far below what the network itself is wrong by
                    n = std::move (small);
            }
        }
        if (! f.finished())
            throw std::runtime_error ("The network has another structure than this version knows.");
    }
    catch (const std::exception& e)
    {
        error = e.what();
        return nullptr;
    }
    return n;
}

Steering CoreNet::steer (const float* voice) const
{
    Steering s;
    std::vector<float> ab ((std::size_t) (2 * width));
    for (const auto& b : blocks)
    {
        b.steer.run (voice, ab.data());
        for (int i = 0; i < width; ++i)
            s.multiply.push_back (1.0f + ab[(std::size_t) i]);
        s.add.insert (s.add.end(), ab.begin() + width, ab.end());
    }
    return s;
}

std::vector<float> CoreNet::identify (const std::vector<std::array<float, (std::size_t) kEnvelope>>& envelope, const std::vector<CoreInput>& input) const
{
    const int T = (int) std::min (envelope.size(), input.size()), id = enter.out;
    std::vector<BlockState> states (identityBlocks.size());
    for (std::size_t i = 0; i < states.size(); ++i)
        states[i].prepare (identityBlocks[i]);
    std::vector<float> in ((std::size_t) enter.in), x ((std::size_t) id), all;
    all.reserve ((std::size_t) (T * id));
    for (int t = 0; t < T; ++t)
    {
        const auto i = (std::size_t) t;
        for (int k = 0; k < kEnvelope; ++k)
            in[(std::size_t) k] = envelope[i][(std::size_t) k] / 20.0f;
        std::copy (input[i].performance.begin(), input[i].performance.end(), in.begin() + kEnvelope);
        for (int k = 0; k < kContent; ++k)
            in[(std::size_t) (kEnvelope + kPerformance + k)] = 0.5f * input[i].content[(std::size_t) k];
        enter.run (in.data(), x.data());
        all.insert (all.end(), x.begin(), x.end());
    }
    // Every layer sees zeros beyond the ends of its own input.
    const std::vector<float> zeros ((std::size_t) id, 0.0f);
    for (std::size_t b = 0; b < identityBlocks.size(); ++b)
    {
        std::vector<float> next (all.size());
        const int a = identityBlocks[b].ahead;
        for (int t = 0; t < T + a; ++t)
        {
            states[b].push (identityBlocks[b], t < T ? all.data() + t * id : zeros.data(), nullptr, nullptr, x.data());
            if (t >= a)
                std::copy (x.begin(), x.end(), next.begin() + (t - a) * id);
        }
        all = std::move (next);
    }
    // Four looks at the frames, mean and spread of each.
    std::vector<double> sum ((std::size_t) (4 * id), 0.0), square (sum), weight (4, 0.0), top (4, -1.0e30);
    std::vector<float> scores ((std::size_t) (T * 4));
    for (int t = 0; t < T; ++t)
    {
        look.run (all.data() + t * id, scores.data() + 4 * t);
        for (std::size_t k = 0; k < 4; ++k)
            top[k] = std::max (top[k], (double) scores[(std::size_t) (4 * t) + k]);
    }
    for (int t = 0; t < T; ++t)
        for (int k = 0; k < 4; ++k)
        {
            const double w = std::exp (scores[(std::size_t) (4 * t + k)] - top[(std::size_t) k]);
            weight[(std::size_t) k] += w;
            for (int c = 0; c < id; ++c)
            {
                const double v = all[(std::size_t) (t * id + c)];
                sum[(std::size_t) (k * id + c)] += w * v;
                square[(std::size_t) (k * id + c)] += w * v * v;
            }
        }
    std::vector<float> pooled ((std::size_t) (8 * id)), g ((std::size_t) voiceWidth);
    for (int k = 0; k < 4; ++k)
        for (int c = 0; c < id; ++c)
        {
            const auto i = (std::size_t) (k * id + c);
            const double m = sum[i] / std::max (weight[(std::size_t) k], 1.0e-30), s = square[i] / std::max (weight[(std::size_t) k], 1.0e-30) - m * m;
            pooled[i + (std::size_t) (k * id)] = (float) m; // look k: means, then spreads
            pooled[i + (std::size_t) ((k + 1) * id)] = (float) std::sqrt (std::max (s, 0.0) + 1.0e-4);
        }
    leave.run (pooled.data(), g.data());
    double p = 0.0;
    for (const float v : g)
        p += (double) v * v;
    const auto r = (float) (1.0 / std::sqrt (p / voiceWidth + 1.0e-5));
    for (auto& v : g)
        v *= r;
    return g;
}

void CoreStream::prepare (std::shared_ptr<const CoreNet> net)
{
    core = std::move (net);
    stack.prepare (core->blocks);
    x.assign ((std::size_t) core->width, 0.0f);
    side.assign ((std::size_t) std::max (core->width, 64), 0.0f);
}

void CoreStream::reset() noexcept { stack.reset(); }

void CoreStream::begin (const CoreInput* in) noexcept
{
    if (in != nullptr)
    {
        float hidden[64], extra[64];
        core->performanceIn.run (in->performance.data(), hidden);
        gelu (hidden, extra, 64);
        core->performanceOut.run (hidden, side.data());
        core->content.run (in->content.data(), x.data());
        for (std::size_t i = 0; i < x.size(); ++i)
            x[i] += side[i];
    }
    stack.begin (in == nullptr);
}

int CoreStream::finish (float* features) noexcept
{
    normalise (x.data(), core->gain.data(), core->width);
    core->features.run (x.data(), features);
    return stack.finish();
}

int CoreStream::push (const CoreInput* in, const Steering& s, float* features) noexcept
{
    begin (in);
    for (int b = 0; b < (int) core->blocks.size(); ++b)
        step (s, b);
    return finish (features);
}
} // namespace zygote::voice
