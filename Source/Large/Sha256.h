#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace zygote::large
{
/** Fingerprint of a file (FIPS 180-4), fed piece by piece. */
class Sha256
{
public:
    void add (const void* bytes, std::size_t count) noexcept;
    /** 64 lower-case digits. Nothing may be added afterwards. */
    [[nodiscard]] std::string finish() noexcept;

private:
    void block (const std::uint8_t* p) noexcept;
    std::array<std::uint32_t, 8> h { 0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19 };
    std::array<std::uint8_t, 64> rest {};
    std::uint64_t total = 0;
};
} // namespace zygote::large
