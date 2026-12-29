#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace zygote::large
{
/** Numbers in rows, the last dimension runs fastest. */
struct Array
{
    std::vector<std::int64_t> shape;
    std::vector<float> data;
};

/** A graphics card, by the number that DirectX gives it. */
struct Card
{
    int index = 0;
    std::string name;
    std::uint64_t memory = 0; // of its own, in bytes
};

/** Numbers that a network has left where it reckons, on a card for instance, to be told them again at its next step. */
class Kept
{
public:
    virtual ~Kept() = default;
};
using Memory = std::vector<std::shared_ptr<const Kept>>;

/** One graph, opened on one device. Not to be used by two threads at once. */
class Network
{
public:
    virtual ~Network() = default;
    /** given: one array for every input of the graph, in its order; whole numbers and those of 16 bits are made of it where the graph wants them. The answers come in the order of its outputs. */
    [[nodiscard]] virtual bool run (const std::vector<Array>& given, std::vector<Array>& answers, std::string& error) = 0;

    struct Recall
    {
        std::size_t spoken = 0;  // so many answers come back as numbers;
        std::size_t renewed = 0; // so many after them take the places of the first ones in the memory,
        bool here = true;        // and stay on the device. Otherwise in main memory, from where another network can take them
    };
    /** The same for a graph with a memory: what it is told after `given` lies in `memory`, wherever that is. */
    [[nodiscard]] virtual bool run (const std::vector<Array>& given, const Recall& how, Memory& memory, std::vector<Array>& answers, std::string& error) = 0;
    /** A memory in which nothing is yet: zeros in the shape of this input. */
    [[nodiscard]] virtual std::shared_ptr<const Kept> blank (std::size_t input, std::string& error) = 0;
    /** How many numbers a row of this input has (its last dimension); 0 if the graph has no input of this name. */
    [[nodiscard]] virtual std::int64_t width (const std::string& input) const = 0;
};

/** ONNX Runtime (Microsoft, MIT), opened when it is needed. The graphs run on any graphics card with DirectX 12, through the DirectML that
    Windows brings along, or on the processor. */
class Runtime
{
public:
    virtual ~Runtime() = default;

    struct Options
    {
        int card = -1;   // -1: the processor
        int threads = 0; // of the processor; 0: one for every core
        /** Sizes that are known beforehand ("frames", 1723): a card then works out the whole graph at once. */
        std::vector<std::pair<std::string, std::int64_t>> sizes;
    };

    /** Null with a message where the library is missing, too old, or no library at all. */
    [[nodiscard]] static std::shared_ptr<const Runtime> open (const std::filesystem::path& library, std::string& error);
    /** The weights of a graph lie beside it. */
    [[nodiscard]] virtual std::unique_ptr<Network> network (const std::filesystem::path& graph, const Options& options, std::string& error) const = 0;
    [[nodiscard]] virtual std::string version() const = 0;

    /** Cards that can be used, the strongest first. Emulated ones are left out. */
    [[nodiscard]] static std::vector<Card> cards();
};
} // namespace zygote::large
