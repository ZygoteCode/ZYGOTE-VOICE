#include "DSP/Neural/FrameNet.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace zygote::voice
{
bool FrameNet::load (const void* data, std::size_t size, const char* kind, int in, int out, std::string& error, bool exact)
{
    WeightFile f;
    if (! f.read (data, size, error))
        return false;
    try
    {
        const auto& j = description = f.description();
        if (j.find ("\"kind\": \"" + std::string (kind) + "\"") == std::string::npos)
            throw std::runtime_error ("This network has another purpose.");
        inputs = in;
        outputs = out;
        const int d = width = numberOf (j, "width"), wide = numberOf (j, "wide", 3);
        const auto ahead = listOf (j, "ahead");
        if (d < 8 || d > 4096 || wide < 1 || wide > 8 || ahead.empty() || ahead.size() > 64)
            throw std::runtime_error ("The network has another structure than this version knows.");
        enter.load (f, in, d);
        for (const int a : ahead)
        {
            if (a < 0 || a > 3)
                throw std::runtime_error ("The network has another structure than this version knows.");
            blocks.emplace_back().load (f, d, 7, a, 0, wide * d);
            lookahead += a;
        }
        gain = f.take ((std::size_t) d);
        leave.load (f, d, out);
        const int frames = numberOf (j, "check_frames");
        if (frames > 0)
        {
            const auto asked = f.take ((std::size_t) (frames * in)), want = f.take ((std::size_t) (frames * out));
            // Relative error of all answers together; worst: largest difference of a single number.
            const auto check = [&] (const FrameNet& net, double& worst) {
                FrameStream s;
                s.prepare (std::shared_ptr<const FrameNet> (std::shared_ptr<const FrameNet> {}, &net));
                std::vector<float> y ((std::size_t) out);
                double error2 = 0.0, power = 1.0e-20;
                for (int t = 0; t < frames + net.lookahead; ++t)
                {
                    const int at = s.push (t < frames ? asked.data() + t * in : nullptr, y.data());
                    if (at >= 0)
                        for (std::size_t i = 0; i < y.size(); ++i)
                        {
                            const double w = want[(std::size_t) at * y.size() + i], e = y[i] - w;
                            worst = std::max (worst, std::abs (e));
                            error2 += e * e;
                            power += w * w;
                        }
                }
                return std::sqrt (error2 / power);
            };
            double worst = 0.0;
            const double off = check (*this, worst);
            if (! (worst < 2.0e-2 || off < 1.0e-4))
                throw std::runtime_error ("The network does not compute here what it did in training.");
            if (! exact)
            {
                auto small = *this;
                small.enter.compact();
                small.leave.compact();
                for (auto& b : small.blocks)
                    b.compact();
                if (check (small, worst) < 0.08) // far below what the network itself is wrong by
                    *this = std::move (small);
            }
        }
        if (! f.finished())
            throw std::runtime_error ("The network has another structure than this version knows.");
    }
    catch (const std::exception& e)
    {
        error = e.what();
        return false;
    }
    return true;
}

void FrameStream::prepare (std::shared_ptr<const FrameNet> net)
{
    network = std::move (net);
    stack.prepare (network->blocks);
    x.assign ((std::size_t) network->width, 0.0f);
}

void FrameStream::begin (const float* in) noexcept
{
    if (in != nullptr)
        network->enter.run (in, x.data());
    stack.begin (in == nullptr);
}

int FrameStream::finish (float* out) noexcept
{
    normalise (x.data(), network->gain.data(), network->width);
    network->leave.run (x.data(), out);
    return stack.finish();
}

int FrameStream::push (const float* in, float* out) noexcept
{
    begin (in);
    for (int b = 0; b < (int) network->blocks.size(); ++b)
        step (b);
    return finish (out);
}
} // namespace zygote::voice
