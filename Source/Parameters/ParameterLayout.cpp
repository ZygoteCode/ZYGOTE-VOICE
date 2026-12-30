#include "Parameters/ParameterLayout.h"

namespace zygote::params
{
using namespace juce;
using voice::Param;
using voice::Section;
using voice::Unit;

namespace
{
float parse (Param p, const String& text)
{
    const auto unit = voice::paramInfo (p).unit;
    const auto s = text.trim().replaceCharacter (',', '.');
    const float v = s.getFloatValue();
    if (p == Param::LayerPan) // "30 L", "C", "30 R", or a signed number
        return s.containsIgnoreCase ("l") ? -std::abs (v) : v;
    if (unit == Unit::Seconds && s.containsIgnoreCase ("ms"))
        return 0.001f * v;
    if (unit == Unit::Hertz && s.containsIgnoreCase ("k"))
        return 1000.0f * v;
    return unit == Unit::Ms && s.containsIgnoreCase ("s") && ! s.containsIgnoreCase ("ms") ? 1000.0f * v : v; // "Auto" is 0
}
} // namespace

String idOf (Param p) { return voice::paramInfo (p).id; }

StringArray choicesOf (const RangedAudioParameter& p)
{
    if (const auto* c = dynamic_cast<const AudioParameterChoice*> (&p))
        return c->choices;
    return {};
}

int valueOfChoice (const RangedAudioParameter& p, const String& name) { return choicesOf (p).indexOf (name, true); }

String hostName (Param p)
{
    const auto& info = voice::paramInfo (p);
    return (info.section == Section::Lane && p != Param::LayerOn ? "Second Lane " : info.section == Section::Rvc ? "RVC " : info.section == Section::RvcFile ? "RVC File " : "") + String (info.name);
}

String valueText (Param p, float v)
{
    const auto& info = voice::paramInfo (p);
    const auto sign = [] (float x) { return x > 0.0049f ? "+" : ""; };
    switch (info.unit)
    {
        case Unit::Percent: return p == Param::LayerPan ? (std::abs (v) < 0.5f ? String ("C") : String (roundToInt (std::abs (v))) + (v < 0.0f ? " L" : " R")) : String (roundToInt (v)) + " %";
        case Unit::Db: return (v > 0.05f && p != Param::RvcFileCleanupDb ? "+" : "") + String (std::abs (v) < 0.05f ? 0.0f : v, 1) + " dB";
        case Unit::Semitones: return sign (v) + String (std::abs (v) < 0.005f ? 0.0f : v, 2) + " st";
        case Unit::Ms: return p == Param::RvcChunk && v < 20.0f ? String ("Auto") : String (v, v < 9.95f ? 1 : 0) + " ms";
        case Unit::Seconds: return String (v, 1) + " s";
        case Unit::Hertz: return String (roundToInt (v)) + " Hz";
        case Unit::Number: return String (v, 2);
        case Unit::Count: return String (roundToInt (v));
        case Unit::Choice: return StringArray::fromTokens (String (info.labels), "|", {})[roundToInt (v)];
        case Unit::Toggle: return v >= 0.5f ? "On" : "Off";
    }
    return String (v);
}

bool isMonitoringParameter (const String& parameterId)
{
    const auto p = voice::findParam (parameterId.toStdString());
    return p == Param::Bypass || p == Param::Monitor || p == Param::GainMatch;
}

bool isExcludedFromPresets (const String& parameterId)
{
    switch (voice::findParam (parameterId.toStdString()))
    {
        case Param::Quality: // these belong to the computer
        case Param::RvcChunk:
        case Param::RvcSpeaker: // and these to the voice
        case Param::RvcEmbedder:
        case Param::RvcFileSpeaker:
        case Param::RvcFileEmbedder: return true;
        default: return isMonitoringParameter (parameterId);
    }
}

namespace
{
/** Nothing that opens networks again or changes the latency, and nothing that counts for files only. */
bool isAutomatable (Param p)
{
    switch (p)
    {
        case Param::Quality:
        case Param::RvcEar:
        case Param::RvcEmbedder:
        case Param::RvcChunk:
        case Param::RvcCrossfade:
        case Param::RvcExtra: return false;
        default: return voice::paramInfo (p).section != Section::RvcFile;
    }
}
} // namespace

AudioProcessorValueTreeState::ParameterLayout createParameterLayout()
{
    AudioProcessorValueTreeState::ParameterLayout layout;
    const auto make = [] (Param p) -> std::unique_ptr<RangedAudioParameter> {
        const auto& info = voice::paramInfo (p);
        const ParameterID pid { info.id, 1 };
        const auto name = hostName (p);
        if (info.unit == Unit::Choice)
            return std::make_unique<AudioParameterChoice> (pid, name, StringArray::fromTokens (String (info.labels), "|", {}), roundToInt (info.defaultValue),
                                                           AudioParameterChoiceAttributes().withAutomatable (isAutomatable (p)));
        if (info.unit == Unit::Toggle)
            return std::make_unique<AudioParameterBool> (pid, name, info.defaultValue >= 0.5f, AudioParameterBoolAttributes().withAutomatable (isAutomatable (p)));
        NormalisableRange<float> range (info.minimum, info.maximum, info.unit == Unit::Count ? 1.0f : 0.0f);
        if (info.mid > info.minimum && info.mid < info.maximum && info.mid != 0.0f)
            range.setSkewForCentre (info.mid);
        return std::make_unique<AudioParameterFloat> (pid, name, range, info.defaultValue,
                                                      AudioParameterFloatAttributes()
                                                          .withAutomatable (isAutomatable (p))
                                                          .withStringFromValueFunction ([p] (float v, int) { return valueText (p, v); })
                                                          .withValueFromStringFunction ([p] (const String& t) { return parse (p, t); }));
    };
    for (int s = 0; s < voice::kNumSections; ++s)
    {
        auto group = std::make_unique<AudioProcessorParameterGroup> ("section" + String (s), voice::sectionName ((Section) s), "|");
        for (int i = 0; i < voice::kNumParams; ++i)
            if (voice::paramInfo ((Param) i).section == (Section) s)
                group->addChild (make ((Param) i));
        layout.add (std::move (group));
    }
    return layout;
}

ParameterReader::ParameterReader (AudioProcessorValueTreeState& state)
{
    for (int i = 0; i < voice::kNumParams; ++i)
    {
        values[(std::size_t) i] = state.getRawParameterValue (voice::paramInfo ((Param) i).id);
        jassert (values[(std::size_t) i] != nullptr);
    }
}

void ParameterReader::read (voice::ParamSet& p) const noexcept
{
    for (int i = 0; i < voice::kNumParams; ++i)
        p.values[(std::size_t) i] = values[(std::size_t) i]->load (std::memory_order_relaxed);
}
} // namespace zygote::params
