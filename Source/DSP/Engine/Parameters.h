#pragma once

#include <array>
#include <cstddef>
#include <string_view>

namespace zygote::voice
{
enum class Section
{
    Global = 0,
    Restoration,
    Identity,
    Pitch,
    Performance,
    Lane,
    Rvc,    // voices of RVC and Applio, live
    RvcFile // the same for whole files
};
inline constexpr int kNumSections = 8;

enum class Unit
{
    Percent,
    Db,
    Semitones,
    Ms,
    Seconds,
    Hertz,
    Number, // with two decimals
    Count,  // a whole number
    Choice,
    Toggle
};

/** Every parameter of the engine and of the plug-in (ParameterTable.def). */
enum class Param : int
{
#define ZV_FLOAT(e, id, name, section, lo, hi, def, mid, unit) e,
#define ZV_CHOICE(e, id, name, section, def, labels) e,
#define ZV_BOOL(e, id, name, section, def) e,
#include "DSP/Engine/ParameterTable.def"
#undef ZV_FLOAT
#undef ZV_CHOICE
#undef ZV_BOOL
    Count
};
inline constexpr int kNumParams = (int) Param::Count;

struct ParamInfo
{
    const char* id;
    const char* name;
    Section section;
    float minimum, maximum, defaultValue;
    float mid; // value at half travel, 0 = linear
    Unit unit;
    const char* labels; // choices, separated by '|'
};
[[nodiscard]] const ParamInfo& paramInfo (Param p) noexcept;
/** Parameter with this identifier, Param::Count when unknown. */
[[nodiscard]] Param findParam (std::string_view id) noexcept;
[[nodiscard]] const char* sectionName (Section s) noexcept;

enum class Quality
{
    Live = 0,
    Balanced,
    High,
    NaturalFast, // the natural engine (Large/NaturalLive.h)
    Natural,
    Rvc // a voice that somebody has trained with RVC or Applio (Large/Rvc/RvcLive.h)
};
inline constexpr int kNumQualities = 3; // of the light engine
/** What the light engine does for a choice: where the natural one is wanted it takes its place, balanced, until that is ready or when it cannot work. */
[[nodiscard]] constexpr int lightOf (int quality) noexcept { return quality >= 0 && quality < kNumQualities ? quality : (int) Quality::Balanced; }
enum class Material
{
    Auto = 0,
    Speech,
    Singing
};
enum class PitchMode
{
    MatchVoice = 0,
    MatchOctave,
    AsPerformed
};
enum class Monitor
{
    Output = 0,
    Difference,
    Harmonics,
    Noise,
    Source
};

/** A complete, plain-value parameter state. */
struct ParamSet
{
    std::array<float, (std::size_t) kNumParams> values {};
    ParamSet() noexcept;
    [[nodiscard]] float operator[] (Param p) const noexcept { return values[(std::size_t) p]; }
    float& operator[] (Param p) noexcept { return values[(std::size_t) p]; }
    [[nodiscard]] bool on (Param p) const noexcept { return values[(std::size_t) p] >= 0.5f; }
    [[nodiscard]] int choice (Param p) const noexcept { return (int) (values[(std::size_t) p] + 0.5f); }
    /** Percentages as 0..1. */
    [[nodiscard]] double unit (Param p) const noexcept { return (double) values[(std::size_t) p] * 0.01; }
    [[nodiscard]] double get (Param p) const noexcept { return (double) values[(std::size_t) p]; }
    /** Sets a value clamped to the parameter's range. */
    void set (Param p, double value) noexcept;
};
} // namespace zygote::voice
