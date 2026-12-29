#include "DSP/Neural/Layers.h"

#include "DSP/Core/Kernels.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace zygote::voice
{
bool WeightFile::read (const void* data, std::size_t size, std::string& error)
{
    // "ZVN2", length of the description, description, number of tensors, their lengths, their rows (0: floats), the numbers, FNV-1a of
    // everything before. "ZVN1" has no rows: everything is floats.
    const auto* p = static_cast<const std::uint8_t*> (data);
    const auto fail = [&error] (const char* why) {
        error = why;
        return false;
    };
    const bool first1 = data != nullptr && size >= 24 && std::memcmp (p, "ZVN1", 4) == 0;
    if (data == nullptr || size < 24 || (! first1 && std::memcmp (p, "ZVN2", 4) != 0))
        return fail ("This is no ZYGOTE VOICE network.");
    std::uint64_t hash = 14695981039346656037ull, stored = 0;
    for (std::size_t i = 0; i < size - 8; ++i)
        hash = (hash ^ p[i]) * 1099511628211ull;
    std::memcpy (&stored, p + size - 8, 8);
    if (hash != stored)
        return fail ("The network file is damaged.");
    const auto word = [p] (std::size_t at) {
        std::uint32_t v = 0;
        std::memcpy (&v, p + at, 4);
        return v;
    };
    const std::size_t end = size - 8;
    const std::size_t text = word (4);
    if (text > end || 12 + text > end)
        return fail ("The network file is cut off.");
    json.assign (reinterpret_cast<const char*> (p + 8), text);
    const std::size_t count = word (8 + text), first = 12 + text, tables = (first1 ? 4 : 8) * count;
    if (count > 4096 || first + tables > end)
        return fail ("The network file is cut off.");
    lengths.resize (count);
    rows.assign (count, 0);
    std::size_t total = 0;
    for (std::size_t i = 0; i < count; ++i)
    {
        lengths[i] = word (first + 4 * i);
        if (! first1)
            rows[i] = word (first + 4 * (count + i));
        if (rows[i] > lengths[i])
            return fail ("The network file has the wrong length.");
        total += rows[i] > 0 ? 4 * (std::size_t) rows[i] + ((std::size_t) lengths[i] + 3) / 4 * 4 : 4 * (std::size_t) lengths[i];
    }
    if (first + tables + total != end)
        return fail ("The network file has the wrong length.");
    payload.assign (p + first + tables, p + end);
    std::size_t at = 0;
    for (std::size_t i = 0; i < count; ++i)
    {
        const std::size_t floats = rows[i] > 0 ? rows[i] : lengths[i];
        for (std::size_t k = 0; k < floats; ++k)
        {
            float v = 0.0f;
            std::memcpy (&v, payload.data() + at + 4 * k, 4);
            if (! std::isfinite (v))
                return fail ("The network file contains values that are no numbers.");
        }
        at += 4 * floats + (rows[i] > 0 ? ((std::size_t) lengths[i] + 3) / 4 * 4 : 0);
    }
    position = tensor = 0;
    return true;
}

std::vector<float> WeightFile::take (std::size_t count)
{
    if (tensor >= lengths.size() || lengths[tensor] != count || rows[tensor] != 0)
        throw std::runtime_error ("The network has another structure than this version knows.");
    ++tensor;
    std::vector<float> v (count);
    std::memcpy (v.data(), payload.data() + position, 4 * count);
    position += 4 * count;
    return v;
}

void WeightFile::takeCompact (int count, int columns, int stride, std::vector<std::int8_t>& bytes, std::vector<float>& steps)
{
    const auto r = (std::size_t) count, c = (std::size_t) columns;
    if (tensor >= lengths.size() || rows[tensor] != r || lengths[tensor] != r * c)
        throw std::runtime_error ("The network has another structure than this version knows.");
    ++tensor;
    steps.resize (r);
    std::memcpy (steps.data(), payload.data() + position, 4 * r);
    position += 4 * r;
    bytes.assign (r * (std::size_t) stride, 0);
    for (std::size_t i = 0; i < r; ++i)
        std::memcpy (bytes.data() + i * (std::size_t) stride, payload.data() + position + i * c, c);
    position += (r * c + 3) / 4 * 4;
}

void Dense::load (WeightFile& f, int inputs, int outputs)
{
    in = inputs;
    out = outputs;
    if (f.nextIsCompact())
    {
        stride = (in + 15) / 16 * 16;
        f.takeCompact (out, in, stride, bytes, steps);
    }
    else
        weight = f.take ((std::size_t) in * (std::size_t) out);
    bias = f.take ((std::size_t) out);
}

void Dense::compact()
{
    if (out < 16 || in < 16 || ! bytes.empty())
        return;
    stride = (in + 15) / 16 * 16;
    bytes.assign ((std::size_t) stride * (std::size_t) out, 0);
    steps.resize ((std::size_t) out);
    for (int r = 0; r < out; ++r)
    {
        const float* w = weight.data() + (std::ptrdiff_t) r * in;
        float top = 1.0e-20f;
        for (int c = 0; c < in; ++c)
            top = std::max (top, std::abs (w[c]));
        const float step = steps[(std::size_t) r] = top / 127.0f;
        for (int c = 0; c < in; ++c)
            bytes[(std::size_t) r * (std::size_t) stride + (std::size_t) c] = (std::int8_t) std::lround (w[c] / step);
    }
    weight = {};
}

void Dense::run (const float* x, float* y) const noexcept
{
    if (! bytes.empty())
    {
        constexpr int kColumns = 512, kRows = 256; // what the kernel can add up in 32 bits
        kernels().multiplyBytes (bytes.data(), steps.data(), out, std::min (in, kColumns), stride, x, y);
        float part[kRows];
        for (int c = kColumns; c < in; c += kColumns)
            for (int r = 0; r < out; r += kRows)
            {
                const int rows = std::min (kRows, out - r);
                kernels().multiplyBytes (bytes.data() + (std::ptrdiff_t) r * stride + c, steps.data() + r, rows, std::min (in - c, kColumns), stride, x + c, part);
                for (int i = 0; i < rows; ++i)
                    y[r + i] += part[i];
            }
        for (int i = 0; i < out; ++i)
            y[i] += bias[(std::size_t) i];
        return;
    }
    kernels().multiply (weight.data(), out, in, in, x, y);
    for (int i = 0; i < out; ++i)
        y[i] += bias[(std::size_t) i];
}

void gelu (float* x, float* scratch, int n) noexcept
{
    constexpr float a = 0.7978845608f, b = 0.044715f; // sqrt (2 / pi)
    for (int i = 0; i < n; ++i)
        scratch[i] = a * (x[i] + b * x[i] * x[i] * x[i]);
    kernels().tanh (scratch, n);
    for (int i = 0; i < n; ++i)
        x[i] *= 0.5f * (1.0f + scratch[i]);
}

void TimeBlock::load (WeightFile& f, int d, int k, int aheadFrames, int steerWidth, int wideWidth)
{
    width = d;
    kernel = k;
    ahead = aheadFrames;
    wide = wideWidth;
    const auto t = f.take ((std::size_t) (d * k)); // [d][k] in the file: turned, so that a frame lies in one piece
    time.resize (t.size());
    for (int c = 0; c < d; ++c)
        for (int i = 0; i < k; ++i)
            time[(std::size_t) (i * d + c)] = t[(std::size_t) (c * k + i)];
    gain = f.take ((std::size_t) d);
    up.load (f, d, wide);
    down.load (f, wide, d);
    scale = f.take ((std::size_t) d);
    if (steerWidth > 0)
        steer.load (f, steerWidth, 2 * d);
}

void BlockState::prepare (const TimeBlock& b)
{
    ring.assign ((std::size_t) (b.kernel * b.width), 0.0f);
    hidden.assign ((std::size_t) b.width, 0.0f);
    wide.assign ((std::size_t) b.wide, 0.0f);
    scratch.assign ((std::size_t) b.wide, 0.0f);
    position = 0;
}

void BlockState::reset() noexcept
{
    std::fill (ring.begin(), ring.end(), 0.0f);
    position = 0;
}

void BlockState::push (const TimeBlock& b, const float* in, const float* multiply, const float* add, float* out) noexcept
{
    const int d = b.width, k = b.kernel;
    std::copy_n (in, d, ring.begin() + position * d);
    position = position + 1 == k ? 0 : position + 1; // now the oldest frame
    std::fill (hidden.begin(), hidden.end(), 0.0f);
    for (int i = 0; i < k; ++i)
    {
        const float* w = b.time.data() + i * d;
        const float* x = ring.data() + (position + i < k ? position + i : position + i - k) * d;
        for (int c = 0; c < d; ++c)
            hidden[(std::size_t) c] += w[c] * x[c];
    }
    float power = 0.0f;
    for (int c = 0; c < d; ++c)
        power += hidden[(std::size_t) c] * hidden[(std::size_t) c];
    const float g = 1.0f / std::sqrt (power / (float) d + 1.0e-5f);
    for (int c = 0; c < d; ++c)
        hidden[(std::size_t) c] *= g * b.gain[(std::size_t) c];
    if (multiply != nullptr)
        for (int c = 0; c < d; ++c)
            hidden[(std::size_t) c] = hidden[(std::size_t) c] * multiply[c] + add[c];
    b.up.run (hidden.data(), wide.data());
    gelu (wide.data(), scratch.data(), b.wide);
    b.down.run (wide.data(), hidden.data());
    const int centre = position + k - 1 - b.ahead;
    const float* x = ring.data() + (centre < k ? centre : centre - k) * d;
    for (int c = 0; c < d; ++c)
        out[c] = x[c] + hidden[(std::size_t) c] * b.scale[(std::size_t) c];
}

void BlockStack::prepare (const std::vector<TimeBlock>& blocks)
{
    states.assign (blocks.size(), {});
    for (std::size_t i = 0; i < states.size(); ++i)
        states[i].prepare (blocks[i]);
    count = 0;
    end = -1;
}

void BlockStack::reset() noexcept
{
    for (auto& s : states)
        s.reset();
    count = 0;
    end = -1;
}

void BlockStack::begin (bool over) noexcept
{
    if (over && end < 0)
        end = count;
    at = count;
    count = count < 0x3fffffff ? count + 1 : count; // days of sound; then only "far from the beginning" matters
}

void BlockStack::step (const std::vector<TimeBlock>& blocks, const Steering* s, float* x, int block) noexcept
{
    const auto b = (std::size_t) block;
    const int d = blocks[b].width;
    if (at < 0 || (end >= 0 && at >= end))
        std::fill (x, x + d, 0.0f);
    const auto o = (std::ptrdiff_t) b * d;
    states[b].push (blocks[b], x, s != nullptr ? s->multiply.data() + o : nullptr, s != nullptr ? s->add.data() + o : nullptr, x);
    at -= blocks[b].ahead;
}

int numberOf (const std::string& json, const char* key, int otherwise)
{
    const auto at = json.find ("\"" + std::string (key) + "\":");
    return at == std::string::npos ? otherwise : std::atoi (json.c_str() + at + std::string (key).size() + 3);
}

std::vector<int> listOf (const std::string& json, const char* key)
{
    std::vector<int> v;
    auto at = json.find ("\"" + std::string (key) + "\":");
    if (at == std::string::npos)
        return v;
    at = json.find ('[', at);
    const auto end = json.find (']', at);
    while (at < end)
    {
        v.push_back (std::atoi (json.c_str() + at + 1));
        at = json.find (',', at + 1);
    }
    return v;
}

void normalise (float* x, const float* gain, int n) noexcept
{
    float p = 0.0f;
    for (int i = 0; i < n; ++i)
        p += x[i] * x[i];
    const float g = 1.0f / std::sqrt (p / (float) n + 1.0e-5f);
    for (int i = 0; i < n; ++i)
        x[i] *= g * gain[i];
}
} // namespace zygote::voice
