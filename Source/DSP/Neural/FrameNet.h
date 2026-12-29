#pragma once

#include "DSP/Neural/Layers.h"

#include <memory>

namespace zygote::voice
{
/** A network that turns one stream of frames into another: a matrix, blocks that look over time, a matrix (ML/zvista/export.py, stream()).
    Weights only: shared by all streams, never changed. */
class FrameNet
{
public:
    int inputs = 0, outputs = 0, width = 0, lookahead = 0;
    Dense enter, leave;
    std::vector<TimeBlock> blocks;
    std::vector<float> gain; // of the last normalisation
    std::string description;

protected:
    /** False with a message when the file does not fit. The frames that are stored in it are worked out again first.
        exact: with the weights as they were trained, for comparisons with the laboratory; otherwise with weights of one byte, if the
        frames in the file then come out within eight per cent. */
    bool load (const void* data, std::size_t size, const char* kind, int in, int out, std::string& error, bool exact);
};

/** One stream through such a network. Beyond both ends of a phrase every layer sees zeros, as in training. */
class FrameStream
{
public:
    void prepare (std::shared_ptr<const FrameNet> net);
    void reset() noexcept { stack.reset(); }
    /** in = null: the phrase is over; `lookahead` more calls bring the last frames. Returns the number of the frame the answer belongs to;
        negative: not there yet. */
    int push (const float* in, float* out) noexcept;
    /** The same in pieces: begin, step for every block, finish. */
    void begin (const float* in) noexcept;
    void step (int block) noexcept { stack.step (network->blocks, nullptr, x.data(), block); }
    int finish (float* out) noexcept;
    [[nodiscard]] const FrameNet* net() const noexcept { return network.get(); }

private:
    std::shared_ptr<const FrameNet> network;
    BlockStack stack;
    std::vector<float> x;
};
} // namespace zygote::voice
