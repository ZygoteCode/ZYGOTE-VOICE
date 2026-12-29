#pragma once

#include "DSP/Engine/Parameters.h"

namespace zygote::params
{
/** One or two sentences on what a control does (tooltips, manual). Never null. */
[[nodiscard]] const char* helpFor (voice::Param p) noexcept;
} // namespace zygote::params
