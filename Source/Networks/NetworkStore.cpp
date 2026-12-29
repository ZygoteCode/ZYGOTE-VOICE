#include "Networks/NetworkStore.h"

#if __has_include(<ZygoteVoiceModels.h>)
 #include <ZygoteVoiceModels.h>
 #define ZYGOTE_HAS_MODELS 1
#endif

namespace zygote::networks
{
NetworkStore::Source& NetworkStore::sourceOverride()
{
    static Source s;
    return s;
}

NetworkStore::NetworkStore()
{
    std::vector<std::pair<juce::String, juce::MemoryBlock>> files;
    if (sourceOverride())
        files = sourceOverride()();
#if ZYGOTE_HAS_MODELS
    else
        for (int i = 0; i < ZygoteVoiceModels::namedResourceListSize; ++i)
        {
            int size = 0;
            if (const char* data = ZygoteVoiceModels::getNamedResource (ZygoteVoiceModels::namedResourceList[i], size))
                files.emplace_back (ZygoteVoiceModels::getNamedResourceOriginalFilename (ZygoteVoiceModels::namedResourceList[i]), juce::MemoryBlock (data, (std::size_t) size));
        }
#endif
    static constexpr const char* names[] = { "live", "balanced", "high" };
    // What the pitch tracker and the frames may cost in time: Live answers fast, High hears everything.
    static constexpr int lookahead[] = { 0, 4, 16 };
    static constexpr double lowest[] = { 75.0, 65.0, 60.0 }, reach[] = { 0.006, 0.015, 0.03 };
    std::uint64_t hash = 14695981039346656037ull;
    for (const auto& [file, data] : files)
    {
        Entry e { file, {}, {}, (int) data.getSize() };
        std::string error;
        for (int q = 0; q < voice::kNumQualities; ++q)
        {
            auto& s = setup[(std::size_t) q];
            if (file == juce::String ("listener_") + names[q] + ".zvn")
            {
                s.listener = voice::ListenerNet::read (data.getData(), data.getSize(), error);
                e.description = s.listener != nullptr ? juce::String (s.listener->description) : juce::String();
            }
            else if (file == juce::String ("core_") + names[q] + ".zvn")
            {
                s.core = voice::CoreNet::read (data.getData(), data.getSize(), error);
                e.description = s.core != nullptr ? juce::String (s.core->description) : juce::String();
            }
            else if (file == juce::String ("mender_") + names[q] + ".zvn")
            {
                s.mender = voice::MenderNet::read (data.getData(), data.getSize(), error);
                e.description = s.mender != nullptr ? juce::String (s.mender->description) : juce::String();
            }
        }
        e.problem = error;
        list.push_back (e);
        for (std::size_t i = 0; i < data.getSize(); ++i)
            hash = (hash ^ (std::uint8_t) static_cast<const char*> (data.getData())[i]) * 1099511628211ull;
    }
    for (int q = 0; q < voice::kNumQualities; ++q)
    {
        auto& s = setup[(std::size_t) q];
        s.pitchLookahead = lookahead[q];
        s.lowestHz = lowest[q];
        s.slopeReach = reach[q];
        s.quick = q == 0;
    }
    const auto borrow = [this] (int to, int from) {
        auto &a = setup[(std::size_t) to], &b = setup[(std::size_t) from];
        if (! a.ready() && b.ready())
        {
            a.listener = b.listener;
            a.core = b.core;
        }
        if (a.mender == nullptr)
            a.mender = b.mender;
    };
    borrow (1, 2);
    borrow (1, 0);
    borrow (0, 1);
    borrow (2, 1);
    if (setup[1].ready())
        name = juce::String::toHexString ((juce::int64) hash);
}
} // namespace zygote::networks
