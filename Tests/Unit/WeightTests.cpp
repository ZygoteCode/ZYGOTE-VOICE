#include "Support/TinyWeights.h"
#include "Weights/TensorFile.h"

#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <limits>
#include <random>

using namespace zygote::weights;
namespace tiny = zygote::test::tiny;

namespace
{
std::vector<float> numbersOf (const TensorFile& f, std::string_view name)
{
    const auto* t = f.find (name);
    REQUIRE (t != nullptr);
    std::vector<float> v;
    REQUIRE (f.read (*t, v));
    CHECK (v.size() == t->count());
    return v;
}
} // namespace

TEST_CASE ("Archives of PyTorch open as numbers", "[weights]")
{
    std::string error;
    const auto f = TensorFile::open (fromMemory (tiny::torchArchive), error);
    INFO (error);
    REQUIRE (f != nullptr);
    CHECK (numbersOf (*f, "weight.a") == std::vector<float> { 0.0f, 0.25f, 0.5f, 0.75f, 1.0f, 1.25f });
    CHECK (f->find ("weight.a")->shape == std::vector<std::int64_t> { 2, 3 });
    // The same storage, read in another order and in part.
    CHECK (numbersOf (*f, "weight.turned") == std::vector<float> { 0.0f, 0.75f, 0.25f, 1.0f, 0.5f, 1.25f });
    CHECK (numbersOf (*f, "weight.inner") == std::vector<float> { 0.25f, 0.5f, 1.0f, 1.25f });
    const auto half = numbersOf (*f, "weight.half");
    CHECK ((half[0] == 1.5f && half[1] == -2.0f && std::abs (half[2] - 5.9604645e-8f) < 1.0e-14f && half[3] == std::numeric_limits<float>::infinity()));
    CHECK (numbersOf (*f, "weight.whole") == std::vector<float> { 3.0f, -7.0f });
    CHECK (numbersOf (*f, "weight.one") == std::vector<float> { 2.5f });
    CHECK (numbersOf (*f, "weight.brain") == std::vector<float> { 0.5f, -3.0f });
    CHECK (numbersOf (*f, "weight.learnt") == std::vector<float> { 9.0f });
    CHECK (numbersOf (*f, "weight.empty").empty());
    CHECK (f->tensors().size() == 9);
    REQUIRE (f->note ("sr") != nullptr);
    CHECK (std::get<std::string> (f->note ("sr")->value) == "48k");
    CHECK (std::get<std::int64_t> (f->note ("config.0")->value) == 1025);
    CHECK (std::get<std::int64_t> (f->note ("config.2.1")->value) == 7);
    CHECK (std::get<double> (f->note ("rate")->value) == 0.25);
    CHECK (f->note ("nothing") == nullptr);
}

TEST_CASE ("safetensors open as numbers", "[weights]")
{
    std::string error;
    const auto f = TensorFile::open (fromMemory (tiny::safe), error);
    INFO (error);
    REQUIRE (f != nullptr);
    CHECK (numbersOf (*f, "x.weight") == std::vector<float> { 0.0f, 0.25f, 0.5f, 0.75f, 1.0f, 1.25f });
    CHECK (numbersOf (*f, "y") == std::vector<float> { 3.0f, -7.0f });
    CHECK (numbersOf (*f, "z") == std::vector<float> { 1.5f });
    CHECK (std::get<std::string> (f->note ("format")->value) == "pt");
}

TEST_CASE ("Files that are more than numbers are refused", "[weights]")
{
    std::string error;
    CHECK (TensorFile::open (fromMemory (tiny::evil), error) == nullptr);
    CHECK (error.find ("os system") != std::string::npos);
    CHECK (TensorFile::open (fromMemory (tiny::laughs), error) == nullptr);
    CHECK (TensorFile::open (fromMemory (tiny::oldTorch), error) == nullptr);
    CHECK (TensorFile::open (fromMemory ({}), error) == nullptr);
    CHECK (TensorFile::open (fromFile ("no such file"), error) == nullptr);
    CHECK (! error.empty());
}

TEST_CASE ("Damaged weights do no harm", "[weights]")
{
    // Cut off at every place, and with wrong bytes everywhere: an answer or a refusal, never a crash or an endless wait.
    std::string error;
    const auto tryAll = [&error] (std::vector<std::uint8_t> bytes) {
        if (const auto f = TensorFile::open (fromMemory (std::move (bytes)), error))
            for (const auto& t : f->tensors())
            {
                std::vector<float> v;
                if (t.count() < 1000000)
                    (void) f->read (t, v);
            }
    };
    std::mt19937 rng (1);
    for (const auto* file : { &tiny::torchArchive, &tiny::safe, &tiny::evil })
    {
        for (std::size_t n = 0; n < file->size(); n += 1 + file->size() / 700)
            tryAll ({ file->begin(), file->begin() + (std::ptrdiff_t) n });
        for (int k = 0; k < 6000; ++k)
        {
            auto b = *file;
            for (int j = 0; j < 1 + k % 4; ++j)
                b[rng() % b.size()] = (std::uint8_t) rng();
            tryAll (std::move (b));
        }
    }
    SUCCEED();
}
