#pragma once

#include <juce_audio_processors/juce_audio_processors.h>

#include "DSP/Engine/Parameters.h"

#include <array>

namespace zygote::params
{
/** Version of the saved state layout (stored as an attribute; used to migrate old sessions). */
inline constexpr int kStateVersion = 1;

/** Identifier, host name and value text of a parameter. Identifiers come from ParameterTable.def and never change: hosts store
    automation and sessions by identifier. */
[[nodiscard]] juce::String idOf (voice::Param p);
[[nodiscard]] juce::String hostName (voice::Param p);
[[nodiscard]] juce::String valueText (voice::Param p, float value);

/** Items of a choice; empty when the parameter is none. */
[[nodiscard]] juce::StringArray choicesOf (const juce::RangedAudioParameter& p);
[[nodiscard]] int valueOfChoice (const juce::RangedAudioParameter& p, const juce::String& name);

/** Monitoring switches (bypass, monitor, loudness match): not part of presets, undo steps or the A/B comparison. */
[[nodiscard]] bool isMonitoringParameter (const juce::String& parameterId);
/** Parameters that presets neither store nor apply: the monitoring switches and the quality, which belongs to the computer. */
[[nodiscard]] bool isExcludedFromPresets (const juce::String& parameterId);

[[nodiscard]] juce::AudioProcessorValueTreeState::ParameterLayout createParameterLayout();

/** Cached raw-value pointers, read once per audio block into the engine parameters (RT-safe). */
class ParameterReader
{
public:
    explicit ParameterReader (juce::AudioProcessorValueTreeState& state);
    void read (voice::ParamSet& p) const noexcept;

private:
    std::array<std::atomic<float>*, (std::size_t) voice::kNumParams> values {};
};
} // namespace zygote::params
