#include "DSP/Engine/Parameters.h"

#include <algorithm>
#include <cmath>

namespace zygote::voice
{
namespace
{
constexpr ParamInfo kTable[] = {
#define ZV_FLOAT(e, id, name, section, lo, hi, def, mid, unit) \
    { id, name, Section::section, (float) (lo), (float) (hi), (float) (def), (float) (mid), Unit::unit, "" },
#define ZV_CHOICE(e, id, name, section, def, labels) \
    { id, name, Section::section, 0.0f, -1.0f, (float) (def), 0.0f, Unit::Choice, labels },
#define ZV_BOOL(e, id, name, section, def) \
    { id, name, Section::section, 0.0f, 1.0f, (float) (def), 0.0f, Unit::Toggle, "" },
#include "DSP/Engine/ParameterTable.def"
#undef ZV_FLOAT
#undef ZV_CHOICE
#undef ZV_BOOL
};
static_assert (sizeof (kTable) / sizeof (kTable[0]) == (std::size_t) kNumParams);

/** The maximum of a choice is the number of labels minus one: filled once here. */
const std::array<ParamInfo, (std::size_t) kNumParams>& table() noexcept
{
    static const auto t = [] {
        std::array<ParamInfo, (std::size_t) kNumParams> a {};
        for (std::size_t i = 0; i < a.size(); ++i)
        {
            a[i] = kTable[i];
            if (a[i].unit == Unit::Choice)
                a[i].maximum = (float) std::count (a[i].labels, a[i].labels + std::string_view (a[i].labels).size(), '|');
        }
        return a;
    }();
    return t;
}
} // namespace

const ParamInfo& paramInfo (Param p) noexcept { return table()[(std::size_t) p]; }

Param findParam (std::string_view id) noexcept
{
    for (int i = 0; i < kNumParams; ++i)
        if (id == table()[(std::size_t) i].id)
            return (Param) i;
    return Param::Count;
}

const char* sectionName (Section s) noexcept
{
    static constexpr const char* names[] = { "Global", "Restoration", "Identity", "Pitch", "Performance", "Second Lane", "RVC Live", "RVC Files" };
    return names[(std::size_t) s];
}

ParamSet::ParamSet() noexcept
{
    for (int i = 0; i < kNumParams; ++i)
        values[(std::size_t) i] = paramInfo ((Param) i).defaultValue;
}

void ParamSet::set (Param p, double value) noexcept
{
    const auto& info = paramInfo (p);
    if (! std::isfinite (value))
        value = info.defaultValue;
    values[(std::size_t) p] = std::clamp ((float) value, info.minimum, info.maximum);
}
} // namespace zygote::voice
