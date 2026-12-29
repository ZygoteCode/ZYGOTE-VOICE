#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace zygote::weights
{
/** Where the bytes of a file come from. */
struct Source
{
    virtual ~Source() = default;
    [[nodiscard]] virtual std::uint64_t size() const = 0;
    [[nodiscard]] virtual bool read (std::uint64_t at, void* to, std::size_t bytes) const = 0;
};
[[nodiscard]] std::shared_ptr<const Source> fromFile (const std::filesystem::path& file);
[[nodiscard]] std::shared_ptr<const Source> fromMemory (std::vector<std::uint8_t> bytes);

enum class Number
{
    f64, f32, f16, bf16, i64, i32, i16, i8, u8, boolean
};
[[nodiscard]] std::size_t sizeOf (Number n) noexcept;

struct Tensor
{
    std::string name; // the way to it, "generator.conv_pre.weight_g"
    Number type = Number::f32;
    std::vector<std::int64_t> shape, stride; // stride in numbers
    std::uint64_t start = 0;                 // of its first number, in bytes from the beginning of the file
    [[nodiscard]] std::uint64_t count() const noexcept;
};

/** What a file says beside its tensors: "sr", "config.3", "info". */
struct Note
{
    std::string name;
    std::variant<std::int64_t, double, std::string> value;
};

/** Weights that others have published, opened as numbers and nothing else: safetensors, and the archives of PyTorch (.pt, .pth, .bin).
    The latter carry a list in the pickle format, a small language that can start any program. Only the words that describe tensors,
    numbers, texts, lists and tables are understood here; at every other word the file is refused. Nothing is ever executed. */
class TensorFile
{
public:
    /** Null with a message when the file is damaged, of another kind, or wants to be more than numbers. */
    [[nodiscard]] static std::unique_ptr<const TensorFile> open (std::shared_ptr<const Source> source, std::string& error);

    [[nodiscard]] const std::vector<Tensor>& tensors() const noexcept { return all; }
    [[nodiscard]] const Tensor* find (std::string_view name) const noexcept;
    [[nodiscard]] const std::vector<Note>& notes() const noexcept { return remarks; }
    [[nodiscard]] const Note* note (std::string_view name) const noexcept;
    /** The numbers of a tensor in the usual order, as floats whatever they are stored as. */
    [[nodiscard]] bool read (const Tensor& t, std::vector<float>& out) const;

private:
    std::shared_ptr<const Source> source;
    std::vector<Tensor> all;
    std::vector<Note> remarks;
};
} // namespace zygote::weights
