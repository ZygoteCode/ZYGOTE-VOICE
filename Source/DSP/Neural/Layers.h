#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace zygote::voice
{
/** Weights of a trained network as they lie in a .zvn file (ML/zvista/export.py): a description, tensors in a fixed order (floats, or
    matrices in steps of one byte with a step for every row), frames with the answers of the training environment, and a checksum of
    all of it. Read-only and shared. */
class WeightFile
{
public:
    /** False with a message when the file is damaged or of another kind. */
    bool read (const void* data, std::size_t size, std::string& error);
    [[nodiscard]] const std::string& description() const noexcept { return json; }
    /** The next tensor, which has to hold exactly this many numbers. Throws std::runtime_error otherwise. */
    [[nodiscard]] std::vector<float> take (std::size_t count);
    /** The next tensor is a matrix in steps of one byte. */
    [[nodiscard]] bool nextIsCompact() const noexcept { return tensor < rows.size() && rows[tensor] > 0; }
    void takeCompact (int count, int columns, int stride, std::vector<std::int8_t>& bytes, std::vector<float>& steps);
    [[nodiscard]] bool finished() const noexcept { return position == payload.size(); }

private:
    std::string json;
    std::vector<std::uint8_t> payload;
    std::vector<std::uint32_t> lengths, rows;
    std::size_t position = 0, tensor = 0;
};

/** y = W x + b */
struct Dense
{
    int in = 0, out = 0;
    std::vector<float> weight, bias; // row after row
    void load (WeightFile& f, int inputs, int outputs);
    void run (const float* x, float* y) const noexcept;
    /** From now on with weights of one byte: a network then fits into the cache of the processor instead of waiting for the memory
        (a block of the Listener: 15 instead of 130 microseconds). */
    void compact();

private:
    int stride = 0;
    std::vector<std::int8_t> bytes;
    std::vector<float> steps; // size of one step, per row
};

/** x tanh-approximated GELU, in place. scratch: as long as x. */
void gelu (float* x, float* scratch, int n) noexcept;

/** Block of the core network: a look over time (depthwise), root mean square normalisation, steering by the voice, a look over the
    channels, added to what came in. */
struct TimeBlock
{
    int width = 0, kernel = 7, ahead = 0, wide = 0;
    std::vector<float> time; // [kernel][width]
    std::vector<float> gain; // of the normalisation
    std::vector<float> scale;
    Dense up, down, steer;
    void load (WeightFile& f, int d, int k, int aheadFrames, int steerWidth, int wideWidth);
    void compact()
    {
        up.compact();
        down.compact();
    }
};

/** What a voice makes of the blocks: scale and shift for every channel. */
struct Steering
{
    std::vector<float> multiply, add; // per block one after the other
};

/** State of one block in one stream. push() takes the frame at t and gives the block's answer for t - ahead. */
class BlockState
{
public:
    void prepare (const TimeBlock& b);
    void reset() noexcept;
    /** multiply / add may be null (no steering). in and out may be the same. */
    void push (const TimeBlock& b, const float* in, const float* multiply, const float* add, float* out) noexcept;

private:
    std::vector<float> ring, hidden, scratch, wide;
    int position = 0;
};

/** A stream through several blocks. Beyond both ends of a phrase every block sees zeros, as in training. */
class BlockStack
{
public:
    void prepare (const std::vector<TimeBlock>& blocks);
    void reset() noexcept;
    /** x: the next frame, turned into the answer in place; its content is ignored when `over`. Returns the number of the frame that
        the answer belongs to; negative: not there yet. */
    int push (const std::vector<TimeBlock>& blocks, const Steering* s, float* x, bool over) noexcept
    {
        begin (over);
        for (int b = 0; b < (int) blocks.size(); ++b)
            step (blocks, s, x, b);
        return finish();
    }
    /** The same in pieces, so that the work of a frame can be spread over the time until the next one. */
    void begin (bool over) noexcept;
    void step (const std::vector<TimeBlock>& blocks, const Steering* s, float* x, int b) noexcept;
    [[nodiscard]] int finish() const noexcept { return at; }

private:
    std::vector<BlockState> states;
    int count = 0, end = -1, at = 0;
};

/** Root mean square normalisation with a learnt gain. */
void normalise (float* x, const float* gain, int n) noexcept;
/** Numbers and lists of the description, which export.py writes without surprises. */
[[nodiscard]] int numberOf (const std::string& json, const char* key, int otherwise = -1);
[[nodiscard]] std::vector<int> listOf (const std::string& json, const char* key);
} // namespace zygote::voice
