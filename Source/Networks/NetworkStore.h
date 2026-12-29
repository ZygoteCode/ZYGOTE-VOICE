#pragma once

#include "DSP/Engine/VoiceEngine.h"

#include <juce_core/juce_core.h>

namespace zygote::networks
{
/** The trained networks that are part of the plug-in (Models/README.md), read once and shared by all instances. A quality without
    networks of its own uses those of the next one; without any the plug-in passes the voice through and says so. */
class NetworkStore
{
public:
    NetworkStore();
    [[nodiscard]] const std::array<voice::QualitySetup, (std::size_t) voice::kNumQualities>& setups() const noexcept { return setup; }
    [[nodiscard]] bool ready() const noexcept { return setup[1].ready(); }
    /** The networks of the restoration are there; without them it only enhances. */
    [[nodiscard]] bool canMend() const noexcept { return setup[1].mender != nullptr; }
    /** Changes with every set of networks: a voice fitted to other networks has to be fitted again. */
    [[nodiscard]] const juce::String& revision() const noexcept { return name; }
    struct Entry
    {
        juce::String file, description, problem;
        int bytes = 0;
    };
    [[nodiscard]] const std::vector<Entry>& entries() const noexcept { return list; }

    /** Tests only: networks from memory in place of those in the binary (before the first instance is made). */
    using Source = std::function<std::vector<std::pair<juce::String, juce::MemoryBlock>>()>;
    static Source& sourceOverride();

private:
    std::array<voice::QualitySetup, (std::size_t) voice::kNumQualities> setup;
    juce::String name { "none" };
    std::vector<Entry> list;
};
} // namespace zygote::networks
