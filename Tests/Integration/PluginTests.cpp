#include "Parameters/ParameterHelp.h"
#include "PluginEditor/PluginEditor.h"
#include "PluginProcessor/PluginProcessor.h"
#include "Support/Echo.h"
#include "Support/Networks.h"
#include "Support/Parrot.h"
#include "Voices/SoundFile.h"

#include <catch2/catch_session.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <chrono>
#include <cmath>
#include <thread>

using namespace zygote;
using voice::Param;
using Slot = voice::VoiceEngine::Slot;

namespace
{
juce::File& scratch()
{
    static juce::File f;
    return f;
}

std::vector<std::pair<juce::String, juce::MemoryBlock>> randomNetworks()
{
    std::vector<std::pair<juce::String, juce::MemoryBlock>> out;
    const std::vector<int> ear[] = { { 1, 0 }, { 2, 1 }, { 3, 3 } }, heart[] = { { 0, 0 }, { 1, 1 }, { 3, 2 } };
    const char* names[] = { "live", "balanced", "high" };
    for (int q = 0; q < 3; ++q)
    {
        const auto l = test::listenerFile (48, ear[q], 5), c = test::coreFile (48, 24, heart[q], (unsigned) (6 + q));
        out.emplace_back (juce::String ("listener_") + names[q] + ".zvn", juce::MemoryBlock (l.data(), l.size()));
        out.emplace_back (juce::String ("core_") + names[q] + ".zvn", juce::MemoryBlock (c.data(), c.size()));
    }
    const auto m = test::menderFile ({}, { 1, 1 }); // one for all qualities: the store lends it
    out.emplace_back ("mender_balanced.zvn", juce::MemoryBlock (m.data(), m.size()));
    return out;
}

juce::File writeWav (const juce::String& name, const std::vector<float>& x, double fs, int channels = 1)
{
    const auto f = scratch().getChildFile (name);
    (void) f.deleteFile();
    std::unique_ptr<juce::OutputStream> s = std::make_unique<juce::FileOutputStream> (f);
    juce::WavAudioFormat wav;
    const auto w = wav.createWriterFor (s, juce::AudioFormatWriterOptions {}.withSampleRate (fs).withNumChannels (channels).withBitsPerSample (24));
    const float* c[] { x.data(), x.data() };
    REQUIRE (w != nullptr);
    REQUIRE (w->writeFromFloatArrays (c, channels, (int) x.size()));
    return f;
}

voices::VoiceFile makeVoice (const juce::String& name, double pitch, unsigned seed)
{
    const juce::SharedResourcePointer<networks::NetworkStore> nets;
    voices::VoiceMaker::Order o;
    o.files = { writeWav (name + ".wav", test::singer (44100.0, 4.0, pitch, seed, 1.12), 44100.0) };
    o.voice.name = name;
    o.voice.consent.confirmed = true;
    o.voice.consent.person = "a synthetic test voice";
    o.voice.consent.date = "2026-12-24";
    o.target = voices::VoiceLibrary::fileFor (name);
    const auto r = voices::VoiceMaker::make (o, *nets, [] (double, const juce::String&) { return true; });
    INFO (r.getErrorMessage());
    REQUIRE (r.wasOk());
    voices::VoiceFile v;
    REQUIRE (voices::VoiceFile::read (o.target, v).wasOk());
    return v;
}

struct Quiet
{
    juce::MidiBuffer midi;
};
void play (ZygoteVoiceProcessor& p, juce::AudioBuffer<float>& b, int block)
{
    Quiet q;
    for (int at = 0; at < b.getNumSamples(); at += block)
    {
        juce::AudioBuffer<float> part (b.getArrayOfWritePointers(), b.getNumChannels(), at, juce::jmin (block, b.getNumSamples() - at));
        p.processBlock (part, q.midi);
    }
}
juce::AudioBuffer<float> stereo (const std::vector<float>& x)
{
    juce::AudioBuffer<float> b (2, (int) x.size());
    b.copyFrom (0, 0, x.data(), (int) x.size());
    b.copyFrom (1, 0, x.data(), (int) x.size());
    return b;
}
} // namespace

TEST_CASE ("Every parameter has an identifier, a name, a help text and a default in range", "[parameters]")
{
    ZygoteVoiceProcessor p;
    CHECK (p.getParameters().size() == voice::kNumParams);
    juce::StringArray ids, names;
    for (int i = 0; i < voice::kNumParams; ++i)
    {
        const auto& info = voice::paramInfo ((Param) i);
        INFO (info.id);
        ids.add (info.id);
        names.add (params::hostName ((Param) i));
        CHECK (juce::String (params::helpFor ((Param) i)).length() > 15);
        CHECK (info.defaultValue >= info.minimum);
        CHECK (info.defaultValue <= info.maximum);
        auto* r = p.getValueTreeState().getParameter (info.id);
        REQUIRE (r != nullptr);
        CHECK (std::abs (r->convertFrom0to1 (r->getDefaultValue()) - info.defaultValue) < 0.01f);
        for (const float x : { 0.0f, 0.3f, 1.0f }) // text and back
        {
            const float legal = r->convertTo0to1 (r->convertFrom0to1 (x)); // choices and switches have steps
            CHECK (std::abs (r->getValueForText (r->getText (legal, 64)) - legal) < 0.06f);
        }
    }
    ids.removeDuplicates (false);
    names.removeDuplicates (true);
    CHECK (ids.size() == voice::kNumParams);
    CHECK (names.size() == voice::kNumParams);
}

TEST_CASE ("Layouts, latency and a plain pass without a voice", "[processor]")
{
    ZygoteVoiceProcessor p;
    using Set = juce::AudioChannelSet;
    CHECK (p.checkBusesLayoutSupported ({ { Set::stereo() }, { Set::stereo() } }));
    CHECK (p.checkBusesLayoutSupported ({ { Set::mono() }, { Set::mono() } }));
    CHECK (p.checkBusesLayoutSupported ({ { Set::mono() }, { Set::stereo() } }));
    CHECK_FALSE (p.checkBusesLayoutSupported ({ { Set::stereo() }, { Set::mono() } }));
    p.setRateAndBufferSizeDetails (48000.0, 256);
    p.prepareToPlay (48000.0, 256);
    const int late = p.getLatencySamples();
    CHECK (late > 0);
    const auto x = test::singer (48000.0, 1.5, 140.0);
    auto b = stereo (x);
    play (p, b, 256);
    float worst = 0.0f;
    for (int i = late; i < b.getNumSamples(); ++i)
        worst = std::max (worst, std::abs (b.getSample (0, i) - x[(std::size_t) (i - late)]));
    CHECK (worst < 5.0e-5f);
}

TEST_CASE ("A voice is made, listed, used, exported and destroyed", "[voices]")
{
    const auto v = makeVoice ("Test Alto", 230.0, 3);
    CHECK (v.report.seconds > 2.0);
    CHECK (v.report.lowestHz > 100.0);
    CHECK (v.recordings.size() == 1);
    CHECK (v.kind == "zero-shot");
    ZygoteVoiceProcessor p;
    p.getLibrary().refresh();
    REQUIRE (p.getLibrary().find (v.id) != nullptr);
    p.prepareToPlay (48000.0, 512);
    p.chooseVoice (Slot::TargetA, v.id);
    CHECK (p.getVoice (Slot::TargetA).problem.isEmpty());
    CHECK (p.getVoice (Slot::TargetA).name == "Test Alto");
    const auto x = test::singer (48000.0, 1.5, 140.0);
    auto b = stereo (x);
    play (p, b, 512);
    double change = 0.0, power = 0.0;
    for (int i = p.getLatencySamples(); i < b.getNumSamples(); ++i)
    {
        change += std::pow (b.getSample (0, i) - x[(std::size_t) (i - p.getLatencySamples())], 2.0);
        power += x[(std::size_t) i] * x[(std::size_t) i];
    }
    CHECK (change > 0.05 * power);

    const auto out = scratch().getChildFile ("exported.zvoice");
    CHECK (p.getLibrary().exportTo (v.id, out, false).wasOk());
    voices::VoiceFile e;
    REQUIRE (voices::VoiceFile::read (out, e).wasOk());
    CHECK (e.recordings.size() == 1);
    CHECK (e.recordings[0].flac.getSize() == 0);
    CHECK (e.consent.person == "a synthetic test voice");
    CHECK (p.getLibrary().import (out).failed()); // already there
    CHECK (p.getLibrary().rename (v.id, "Second Name", { "a", "b" }, "note").wasOk());
    CHECK (p.getLibrary().find (v.id)->header.name == "Second Name");
    const auto file = p.getLibrary().find (v.id)->file;
    CHECK (p.getLibrary().destroy (v.id).wasOk());
    CHECK_FALSE (file.exists());
    CHECK (p.getLibrary().find (v.id) == nullptr);
}

TEST_CASE ("Two voices can be compared by their references", "[voices]")
{
    const auto low = makeVoice ("Compared Low", 130.0, 3), high = makeVoice ("Compared High", 260.0, 3);
    const auto same = low.report.distanceTo (low.report), other = low.report.distanceTo (high.report), back = high.report.distanceTo (low.report);
    CHECK (same[0] == 0.0);
    CHECK (other[0] > 0.3);
    CHECK (std::abs (other[0] - back[0]) < 1.0e-9);
    CHECK (low.report.colour[20] < 0.0f); // it survives the file
    CHECK (high.report.medianHz / low.report.medianHz > 1.8);
}

TEST_CASE ("No voice without consent", "[voices]")
{
    const juce::SharedResourcePointer<networks::NetworkStore> nets;
    voices::VoiceMaker::Order o;
    o.files = { writeWav ("noconsent.wav", test::singer (44100.0, 2.0, 200.0), 44100.0) };
    o.voice.name = "Nobody asked";
    CHECK (voices::VoiceMaker::make (o, *nets, [] (double, const juce::String&) { return true; }).failed());
    o.voice.consent.person = "somebody"; // a name is no confirmation
    CHECK (voices::VoiceMaker::make (o, *nets, [] (double, const juce::String&) { return true; }).failed());
    // A file whose statement was removed is refused.
    auto v = makeVoice ("Consent removed", 210.0, 8);
    v.consent = {};
    const auto f = scratch().getChildFile ("noconsent.zvoice");
    REQUIRE (v.write (f).wasOk());
    voices::VoiceFile r;
    CHECK (voices::VoiceFile::read (f, r).failed());
}

TEST_CASE ("A newer version puts its graphs beside the numbers that are already there", "[large]")
{
    using Store = networks::LargeStore;
    const auto folder = scratch().getChildFile ("Older");
    Store::setPlaces (folder, juce::File (ZYGOTE_ORT_LIBRARY));
    REQUIRE (folder.createDirectory().wasOk());
    // "doctor" as an older version has left it: the right numbers, a graph of the same length with something else in it, none for cards. "guide": numbers of another file.
    const auto part = [] (const char* f) { return Store::partOfThePlugin (f); };
    const auto lay = [&folder] (const juce::String& f, const juce::MemoryBlock& data) { REQUIRE (folder.getChildFile (f).replaceWithData (data.getData(), data.getSize())); };
    const auto numbers = [&] (const char* name) {
        const auto r = large::Recipe::read (name, part ((juce::String (name) + ".txt").toRawUTF8()).toString().toStdString());
        REQUIRE (r);
        juce::MemoryBlock zeros ((std::size_t) r->size, true);
        lay (juce::String (name) + ".weights", zeros);
    };
    numbers ("doctor");
    lay ("doctor.txt", part ("doctor.txt"));
    auto old = part ("doctor.onnx");
    REQUIRE (old.getSize() > 1000);
    old[500] = (char) (old[500] + 1);
    lay ("doctor.onnx", old);
    numbers ("guide");
    const auto table = part ("guide.txt").toString();
    const auto sum = table.fromFirstOccurrenceOf ("sha256\t", false, false).upToFirstOccurrenceOf ("\n", false, false).trim();
    REQUIRE (sum.length() == 64);
    REQUIRE (folder.getChildFile ("guide.txt").replaceWithText (table.replace (sum, juce::String::repeatedString ("0", 64)), false, false, "\n"));
    lay ("guide.onnx", old);
    const auto is = [&] (const juce::File& f, const juce::MemoryBlock& data) { juce::MemoryBlock there; return f.loadFileAsData (there) && there == data; };
    {
        const Store s;
        for (const char* f : { "doctor.onnx", "doctor.card.onnx", "doctor.check" })
        {
            INFO (f);
            CHECK (is (folder.getChildFile (f), part (f)));
        }
        CHECK (is (folder.getChildFile ("guide.onnx"), old)); // that is no network of this version: it is loaded again as a whole
        CHECK_FALSE (folder.getChildFile ("guide.card.onnx").exists());
        CHECK_FALSE (folder.getChildFile ("walker.onnx").exists());
    }
    // What disappears comes back, every time.
    REQUIRE (folder.getChildFile ("doctor.card.onnx").deleteFile());
    {
        const Store s;
        CHECK (is (folder.getChildFile ("doctor.card.onnx"), part ("doctor.card.onnx")));
    }
}

TEST_CASE ("Everything in one place: a folder of networks beside the plug-in", "[large]")
{
    using Store = networks::LargeStore;
    const auto place = scratch().getChildFile ("One place");
    const auto binary = place.getChildFile ("ZYGOTE VOICE.vst3/Contents/x86_64-win/ZYGOTE VOICE.vst3"), beside = place.getChildFile ("Networks");
    REQUIRE (binary.create().wasOk());
    CHECK (Store::besides (binary) == juce::File()); // nobody has asked for it
    REQUIRE (beside.createDirectory().wasOk());
    CHECK (Store::besides (binary) == beside); // empty: an invitation
    REQUIRE (beside.getChildFile ("somebody else.txt").replaceWithText ("not ours"));
    CHECK (Store::besides (binary) == juce::File());
    REQUIRE (beside.getChildFile ("rmvpe.txt").replaceWithText ("a table"));
    CHECK (Store::besides (binary) == beside);
    CHECK (Store::besides (place.getChildFile ("tool/a/b/tool.exe")) == juce::File()); // no bundle
    // The tests have a folder of their own, and everything of it lies there.
    CHECK (Store::folder() == Store::home());
}

TEST_CASE ("Damaged voice files are refused without a crash", "[voices]")
{
    const auto v = makeVoice ("To be damaged", 190.0, 4);
    const auto f = scratch().getChildFile ("damaged.zvoice");
    REQUIRE (v.write (f).wasOk());
    juce::MemoryBlock whole;
    REQUIRE (f.loadFileAsData (whole));
    const juce::SharedResourcePointer<networks::NetworkStore> nets;
    juce::Random rng (5);
    for (int i = 0; i < 60; ++i)
    {
        auto b = whole;
        if (i % 3 == 0)
            b.setSize ((std::size_t) rng.nextInt ((int) whole.getSize()));
        else
            for (int k = 0; k < 1 + i; ++k)
                static_cast<char*> (b.getData())[rng.nextInt ((int) b.getSize())] ^= (char) (1 + rng.nextInt (255));
        REQUIRE (f.replaceWithData (b.getData(), b.getSize()));
        voices::VoiceFile r;
        if (voices::VoiceFile::read (f, r).wasOk())
            (void) r.forEngine (nets->setups(), nets->revision());
    }
    SUCCEED();
}

TEST_CASE ("A session keeps parameters, voices, profile and both comparison slots", "[state]")
{
    const auto v = makeVoice ("Session Voice", 230.0, 3);
    juce::MemoryBlock data;
    {
        ZygoteVoiceProcessor p;
        p.prepareToPlay (48000.0, 512);
        p.getValueTreeState().getParameter ("similarity")->setValueNotifyingHost (0.4f);
        p.getValueTreeState().getParameter ("layerOn")->setValueNotifyingHost (1.0f);
        p.chooseVoice (Slot::TargetA, v.id);
        p.chooseVoice (Slot::Second, v.id);
        p.getStateInformation (data);
    }
    ZygoteVoiceProcessor q;
    q.setStateInformation (data.getData(), (int) data.getSize());
    CHECK (std::abs (q.readSettings()[Param::Similarity] - 40.0f) < 0.1f);
    CHECK (q.readSettings().on (Param::LayerOn));
    CHECK (q.getVoice (Slot::TargetA).name == "Session Voice");
    CHECK (q.getVoice (Slot::TargetB).id.isEmpty());
    CHECK (q.getVoice (Slot::Second).id == v.id);
    // The normal of the recording and that of the restored voice are two things.
    {
        juce::ValueTree t = juce::ValueTree::fromXml (*juce::AudioProcessor::getXmlFromBinary (data.getData(), (int) data.getSize()));
        for (const bool behind : { false, true })
        {
            juce::ValueTree n ("SOURCE_PROFILE");
            n.setProperty ("mu", behind ? 7.5 : 7.0, nullptr);
            n.setProperty ("restored", behind, nullptr);
            t.appendChild (n, nullptr);
        }
        juce::MemoryBlock two;
        juce::AudioProcessor::copyXmlToBinary (*t.createXml(), two);
        ZygoteVoiceProcessor w;
        w.setStateInformation (two.getData(), (int) two.getSize());
        REQUIRE (w.hasProfile());
        CHECK (w.getProfile().normal.mu == 7.0);
        juce::MemoryBlock kept;
        w.getStateInformation (kept);
        ZygoteVoiceProcessor u;
        u.setStateInformation (kept.getData(), (int) kept.getSize());
        juce::ValueTree k = juce::ValueTree::fromXml (*juce::AudioProcessor::getXmlFromBinary (kept.getData(), (int) kept.getSize()));
        int found = 0;
        for (const auto& child : k)
            found += child.hasType ("SOURCE_PROFILE") ? 1 : 0;
        CHECK (found == 2);
        CHECK (u.getProfile().normal.mu == 7.0);
    }
    // Rubbish does nothing.
    const char rubbish[] = "no state at all";
    q.setStateInformation (rubbish, sizeof (rubbish));
    CHECK (std::abs (q.readSettings()[Param::Similarity] - 40.0f) < 0.1f);
    // A voice that is not on this computer is named, and the original passes.
    q.getLibrary().refresh();
    (void) q.getLibrary().destroy (v.id);
    ZygoteVoiceProcessor r;
    r.setStateInformation (data.getData(), (int) data.getSize());
    CHECK (r.getVoice (Slot::TargetA).problem.isNotEmpty());
    CHECK (r.getVoice (Slot::TargetA).name == "Session Voice");
}

TEST_CASE ("A file is converted, aligned with the original and says so", "[file]")
{
    const auto v = makeVoice ("File Voice", 230.0, 3);
    const juce::SharedResourcePointer<networks::NetworkStore> nets;
    voices::FileRenderer::Order o;
    const auto x = test::singer (48000.0, 2.3, 140.0);
    o.input = writeWav ("source.wav", x, 48000.0, 2);
    o.output = scratch().getChildFile ("result.wav");
    o.setups = nets->setups();
    o.voices[0] = v.forEngine (nets->setups(), nets->revision());
    REQUIRE (o.voices[0] != nullptr);
    o.voiceName = v.name;
    o.voiceId = v.id;
    o.parameters.set (Param::Mix, 0.0); // the original comes back: exactly aligned
    const auto r = voices::FileRenderer::render (o, [] (double) { return true; });
    INFO (r.getErrorMessage());
    REQUIRE (r.wasOk());
    juce::AudioFormatManager m;
    m.registerBasicFormats();
    const std::unique_ptr<juce::AudioFormatReader> in (m.createReaderFor (o.output));
    REQUIRE (in != nullptr);
    CHECK (in->lengthInSamples == (juce::int64) x.size());
    CHECK (in->numChannels == 2);
    juce::AudioBuffer<float> b (2, (int) in->lengthInSamples);
    in->read (&b, 0, b.getNumSamples(), 0, true, true);
    float worst = 0.0f;
    for (int i = 0; i < b.getNumSamples(); ++i)
        worst = std::max (worst, std::abs (b.getSample (1, i) - x[(std::size_t) i]));
    CHECK (worst < 1.0e-5f);
    bool said = false;
    for (const auto& k : in->metadataValues.getAllValues())
        said = said || k.contains ("\"synthetic\"");
    CHECK (said);
}

TEST_CASE ("A file is restored without any voice, and the restoration has a normal of its own", "[file][mending]")
{
    const juce::SharedResourcePointer<networks::NetworkStore> nets;
    CHECK (nets->canMend());
    voices::FileRenderer::Order o;
    const auto x = test::singer (48000.0, 2.3, 140.0);
    o.input = writeWav ("dull.wav", x, 48000.0);
    o.setups = nets->setups();
    o.parameters.set (Param::RestoreOn, 1.0);
    o.parameters.set (Param::Enhance, 80.0);
    const auto render = [&o] (const juce::String& name) {
        o.output = scratch().getChildFile (name);
        const auto r = voices::FileRenderer::render (o, [] (double) { return true; });
        INFO (r.getErrorMessage());
        REQUIRE (r.wasOk());
        juce::AudioFormatManager m;
        m.registerBasicFormats();
        const std::unique_ptr<juce::AudioFormatReader> in (m.createReaderFor (o.output));
        REQUIRE (in != nullptr);
        juce::AudioBuffer<float> b (1, (int) in->lengthInSamples);
        in->read (&b, 0, b.getNumSamples(), 0, true, false);
        return b;
    };
    const auto wet = render ("restored.wav");
    REQUIRE (wet.getNumSamples() == (int) x.size());
    double moved = 0.0, power = 0.0;
    for (int i = 0; i < wet.getNumSamples(); ++i)
    {
        moved += std::pow (wet.getSample (0, i) - x[(std::size_t) i], 2.0);
        power += x[(std::size_t) i] * x[(std::size_t) i];
    }
    CHECK (moved > 1.0e-3 * power);
    // A profile that was learnt from the recording itself is not used for the restored voice: the result stays the same.
    voice::KnownSource strange;
    strange.normal.top = -60.0;
    o.profile = std::make_shared<const voice::KnownSource> (strange);
    const auto again = render ("restored again.wav");
    float worst = 0.0f;
    for (int i = 0; i < again.getNumSamples(); ++i)
        worst = std::max (worst, std::abs (again.getSample (0, i) - wet.getSample (0, i)));
    CHECK (worst == 0.0f);
    o.parameters.set (Param::Mix, 0.0); // exactly aligned with the longer latency too
    const auto dry = render ("restored dry.wav");
    worst = 0.0f;
    for (int i = 0; i < dry.getNumSamples(); ++i)
        worst = std::max (worst, std::abs (dry.getSample (0, i) - x[(std::size_t) i]));
    CHECK (worst < 1.0e-5f);
    // A telephone recording: raised to a rate that has room for what it lacks, as long as before.
    const auto low = test::singer (8000.0, 2.0, 140.0);
    o.input = writeWav ("telephone.wav", low, 8000.0);
    o.profile = nullptr;
    o.parameters.set (Param::Mix, 100.0);
    const auto high = render ("telephone restored.wav");
    CHECK (std::abs (high.getNumSamples() - 96000) < 8);
    CHECK (high.getRMSLevel (0, 0, high.getNumSamples()) > 0.003f);
    o.parameters.set (Param::RestoreOn, 0.0); // nothing to do
    CHECK (voices::FileRenderer::render (o, [] (double) { return true; }).failed());
}

TEST_CASE ("The big networks say where they come from, and only the official files are taken", "[large]")
{
    const auto folder = scratch().getChildFile ("Networks");
    networks::LargeStore::setPlaces (folder, juce::File (ZYGOTE_ORT_LIBRARY));
    {
        networks::LargeStore s;
        REQUIRE (s.items().size() == 14); // our own two files, for files and live; four official ones, and eight more for voices of RVC
        using Store = networks::LargeStore;
        CHECK (s.engine() == Store::Natural); // what a file gets unless somebody chooses another
        s.setEngine (Store::Large);
        for (const auto& i : s.items())
        {
            INFO (i.title);
            CHECK (i.purpose.length() > 20);
            CHECK (i.recipe.sha256.size() == 64);
            CHECK (i.recipe.bytes > (i.role[(std::size_t) Store::Rvc] == 3 || i.title == "FCPE" ? 5000000 : 100000000));
            CHECK (juce::URL (juce::String (i.recipe.url)).getScheme() == "https");
            CHECK (i.mayDownload); // their pages state a licence
            CHECK (juce::URL (juce::String (i.recipe.page)).isWellFormed());
            CHECK (juce::String (i.recipe.licence).isNotEmpty());
            CHECK_FALSE (i.installed);
        }
        CHECK (s.items()[0].role == std::array<int, 4> { 0, 0, 0, 2 });
        CHECK (s.items()[1].role == std::array<int, 4> { 0, 2, 0, 2 });
        CHECK (s.items()[2].role == std::array<int, 4> { 0, 1, 2, 2 });
        CHECK (s.items()[3].role == std::array<int, 4> { 0, 0, 0, 1 }); // the scribe: the restoration works without him, but not as well
        CHECK (s.items()[3].more.size() == 2);
        // What one button would load for the natural engine: what is needed first, and nothing that has no address.
        const auto lacking = s.missing (Store::Natural);
        REQUIRE (lacking.size() >= 3);
        CHECK (s.items()[(std::size_t) lacking.front()].role[(std::size_t) Store::Natural] == 2);
        CHECK (s.items()[(std::size_t) lacking.back()].role[(std::size_t) Store::Natural] == 1);
        CHECK (std::all_of (lacking.begin(), lacking.end(), [&s] (int i) { return s.items()[(std::size_t) i].mayDownload && ! s.items()[(std::size_t) i].installed; }));
        CHECK (s.missing (Store::Light).empty());
        CHECK (s.items()[4].role == std::array<int, 4> { 0, 0, 0, 1 }); // the live engine
        CHECK (s.items()[5].role == std::array<int, 4> { 0, 0, 2, 0 });
        CHECK (s.items()[5].more.size() == 1); // and what version 1 of RVC listens to
        CHECK (s.items()[6].title == "FCPE");
        // Voices of RVC: three networks for most of them, the others only if a setting asks for one.
        CHECK (s.missing (Store::Rvc).size() == 3);
        CHECK (s.lacking ({}, Store::Auto, large::PitchEar::Fcpe, false) == std::vector<int> { 5, 6 });
        CHECK (s.lacking ({}, Store::Spin, large::PitchEar::Swift, true).size() == 2);
        CHECK (s.lacking ({}, Store::Custom, large::PitchEar::Crepe, false) == std::vector<int> { -1, 7 });
        {
            Store::Voice v;
            v.kind.embedder = "spin-v2";
            CHECK (Store::embedderOf (v, Store::Auto) == Store::SpinV2);
            CHECK (Store::embedderOf (v, Store::Korean) == Store::Korean);
            CHECK (s.forEngine (v, Store::Auto).ear.filename() == "spin_v2");
            v.kind.version = 1;
            CHECK (Store::embedderOf (v, Store::Korean) == Store::ContentVec);
            v.kind = {};
            v.kind.embedder = "somebody else";
            CHECK (Store::embedderOf (v, Store::Auto) == Store::ContentVec);
        }
        juce::StringArray homes;
        for (const auto& i : s.items())
            homes.add (i.home + "/" + juce::String (i.recipe.name));
        homes.removeDuplicates (true);
        CHECK (homes.size() == (int) s.items().size()); // nobody lies where somebody else does
        CHECK (s.items()[0].more.size() == 8); // guide, words, print; the twin that mends, its guide, its ear and the one that reads, and who says what is ruined
        CHECK (s.items()[4].more.size() == 3); // the twin that mends, and an ear for each
        for (const int own : { 0, 4 })
        {
            CHECK (juce::String (s.items()[(std::size_t) own].recipe.url).startsWith ("https://github.com/ZygoteCode/ZYGOTE-VOICE/releases/download/v"));
            CHECK (juce::String (s.items()[(std::size_t) own].recipe.url).endsWith ("/" + juce::String (s.items()[(std::size_t) own].recipe.file)));
            for (const auto& r : s.items()[(std::size_t) own].more)
                CHECK ((r.sha256 == s.items()[(std::size_t) own].recipe.sha256 && r.name != s.items()[(std::size_t) own].recipe.name));
        }
        CHECK_FALSE (s.ready());
        CHECK_FALSE (s.canWrite());
        s.setEngine (Store::Rvc);
        CHECK_FALSE (s.ready());
        s.setEngine (Store::Natural);
        CHECK_FALSE (s.ready());
        s.setEngine (Store::Light);
        CHECK (s.ready());
        // What is no voice of RVC is refused with a reason, and leaves nothing behind.
        const auto nothing = scratch().getChildFile ("nothing.pth");
        REQUIRE (nothing.replaceWithText ("no archive"));
        REQUIRE (s.addVoice (nothing));
        for (int k = 0; k < 500 && s.working() >= 0; ++k)
            juce::Thread::sleep (10);
        CHECK (s.voiceProblem().isNotEmpty());
        CHECK (s.voices().empty());
        CHECK (s.lastVoice().isEmpty());
        CHECK (s.addIndex ("nobody", nothing).failed());
        REQUIRE (s.setCustomEmbedder (nothing));
        for (int k = 0; k < 500 && s.working() >= 0; ++k)
            juce::Thread::sleep (10);
        CHECK (s.voiceProblem().contains ("HuBERT"));
        CHECK_FALSE (s.hasCustomEmbedder());
        // Another file under the right name.
        const auto wrong = scratch().getChildFile (juce::String (s.items()[1].recipe.file));
        REQUIRE (wrong.replaceWithText ("this is no network"));
        REQUIRE (s.install (1, wrong));
        for (int k = 0; k < 500 && s.working() >= 0; ++k)
            juce::Thread::sleep (10);
        REQUIRE (s.working() < 0);
        CHECK (s.items()[1].problem.isNotEmpty());
        CHECK_FALSE (s.items()[1].installed);
        CHECK (wrong.existsAsFile()); // it belongs to somebody else
        CHECK (folder.getNumberOfChildFiles (juce::File::findFiles, "bigvgan*") == 0);
        // An older version of a network is not taken for the one that is wanted: the table beside it says from which file it is.
        const auto& known = s.items()[1].recipe;
        const auto table = folder.getChildFile (juce::String (known.name) + ".txt");
        const auto lies = [&] (const juce::String& print) { return table.replaceWithText ("zygote weights 1\nfile\t" + juce::String (known.file) + "\nbytes\t" + juce::String ((juce::int64) known.bytes) + "\nsha256\t" + print + "\nsize\t" + juce::String ((juce::int64) known.size) + "\ncopy\t0\t1\tweight\n"); };
        CHECK_FALSE (Store::isFromThatFile (known));
        REQUIRE (lies (juce::String::repeatedString ("0", 64)));
        CHECK_FALSE (Store::isFromThatFile (known));
        REQUIRE (lies (juce::String (known.sha256)));
        CHECK_FALSE (Store::isFromThatFile (known)); // the right file, but laid down in another order
        const auto own = Store::partOfThePlugin (table.getFileName());
        REQUIRE (table.replaceWithData (own.getData(), own.getSize()));
        CHECK (Store::isFromThatFile (known));
        REQUIRE (table.deleteFile());
        s.setEngine (networks::LargeStore::Large);
        s.setCard (-1);
        s.remember (-1, 12.5);
    }
    networks::LargeStore again;
    CHECK (again.engine() == networks::LargeStore::Large);
    CHECK (again.card() == -1);
    CHECK (again.costOf (-1) == 12.5);
    again.setEngine (networks::LargeStore::Light);
}

TEST_CASE ("What is said in a file is written down, corrected, and kept with the session", "[file][text]")
{
    const auto folder = scratch().getChildFile ("Scribe");
    test::installParrot (std::filesystem::path (folder.getFullPathName().toWideCharPointer()));
    const auto input = writeWav ("spoken.wav", test::parrotNoise (44100.0, 32.0, 25.0), 44100.0, 2);
    const auto text = juce::String::fromUTF8 ("ciao no s\xc3\xac");
    voices::FileRenderer::Order o;
    o.input = input;
    o.nets = { juce::String (ZYGOTE_ORT_LIBRARY).toWideCharPointer(), folder.getFullPathName().toWideCharPointer(), -1, 2 };
    o.text.scribe = o.text.only = true;
    voices::SpokenText said;
    double last = 0.0;
    const auto r = voices::FileRenderer::render (o, [&last] (double p) { last = p; return true; }, &said);
    INFO (r.getErrorMessage());
    REQUIRE (r.wasOk());
    CHECK (last == 1.0);
    CHECK (said.isOf (input));
    REQUIRE (said.text == text);
    CHECK (said.script.language == "it");
    CHECK_FALSE (said.isAhead());
    CHECK (voices::FileRenderer::render (o, [] (double p) { return p < 0.5; }, &said).getErrorMessage() == "Stopped.");

    SECTION ("a word that the user has changed is looked for, and is certain")
    {
        o.text.known = said;
        REQUIRE (voices::FileRenderer::render (o, [] (double) { return true; }, &said).wasOk());
        o.text.known = said;
        o.text.known.text = juce::String::fromUTF8 ("ciao nonna s\xc3\xac");
        CHECK (o.text.known.isAhead());
        voices::SpokenText now;
        REQUIRE (voices::FileRenderer::render (o, [] (double) { return true; }, &now).wasOk());
        CHECK (now.text == o.text.known.text);
        REQUIRE (now.script.words.size() == 3);
        CHECK (now.script.words[0].sure < 1.0f);
        CHECK (now.script.words[1].sure == 1.0f);
        now.right = true; // all of them, then
        CHECK (now.isAhead());
        o.text.known = now;
        REQUIRE (voices::FileRenderer::render (o, [] (double) { return true; }, &now).wasOk());
        CHECK (now.script.words[0].sure == 1.0f);
        CHECK_FALSE (now.isAhead());
        CHECK (now.right);
    }
    SECTION ("the renderer hands it over once, when it is done")
    {
        voices::FileRenderer renderer;
        REQUIRE (renderer.start (o));
        for (int k = 0; k < 3000 && renderer.isBusy(); ++k)
            juce::Thread::sleep (10);
        const auto t = renderer.takeText();
        REQUIRE (t != nullptr);
        CHECK (t->text == text);
        CHECK (renderer.takeText() == nullptr);
    }
    SECTION ("the session keeps it, until the file is another one")
    {
        REQUIRE (voices::FileRenderer::render (o, [] (double) { return true; }, &said).wasOk());
        said.right = true;
        said.script.words[1].sure = 0.25f;
        juce::MemoryBlock saved;
        {
            ZygoteVoiceProcessor p;
            p.getSpokenText() = said;
            p.getStateInformation (saved);
        }
        ZygoteVoiceProcessor p;
        p.setStateInformation (saved.getData(), (int) saved.getSize());
        auto& back = p.getSpokenText();
        CHECK (back.isOf (input));
        CHECK (back.text == text);
        CHECK (back.right);
        REQUIRE (back.script.words.size() == said.script.words.size());
        for (std::size_t i = 0; i < back.script.words.size(); ++i)
        {
            CHECK (back.script.words[i].text == said.script.words[i].text);
            CHECK (std::abs (back.script.words[i].start - said.script.words[i].start) < 0.01);
            CHECK (std::abs (back.script.words[i].end - said.script.words[i].end) < 0.01);
            CHECK (std::abs (back.script.words[i].sure - said.script.words[i].sure) < 1.0e-3f);
        }
        back.follow (input);
        CHECK (back.text == text); // the same file in the same state
        (void) writeWav ("spoken.wav", test::parrotNoise (44100.0, 5.0, 2.0), 44100.0);
        CHECK_FALSE (back.isOf (input));
        back.follow (input);
        CHECK (back.text.isEmpty());
        CHECK_FALSE (back.right);
        // What somebody else has written into a session does no harm.
        juce::ValueTree odd (voices::SpokenText::kType);
        odd.setProperty ("file", "nowhere", nullptr);
        CHECK (voices::SpokenText::load (odd).file == juce::File());
        odd.setProperty ("file", input.getFullPathName(), nullptr);
        odd.setProperty ("words", "1 2\nx y z w\n9 3 7 late\n1e999 2 nan far", nullptr);
        for (const auto& w : voices::SpokenText::load (odd).script.words)
            CHECK ((std::isfinite (w.start) && w.end >= w.start && w.sure >= 0.0f && w.sure <= 1.0f));
    }
    SECTION ("a scribe that cannot work says why")
    {
        REQUIRE (folder.getChildFile ("scribe_hand.onnx").deleteFile());
        CHECK (voices::FileRenderer::render (o, [] (double) { return true; }, &said).getErrorMessage().contains ("scribe_hand"));
    }
    SECTION ("without a scribe nothing is written")
    {
        o.text.scribe = false;
        REQUIRE (voices::FileRenderer::render (o, [] (double) { return true; }, &said).wasOk());
        CHECK (said.text.isEmpty());
    }
}

// With the official weights at hand only: ZYGOTE_LARGE = folder with the installed networks, ZYGOTE_CARD = number of a graphics card.
TEST_CASE ("A file goes through the large engine", "[file][large]")
{
    const auto folder = juce::SystemStats::getEnvironmentVariable ("ZYGOTE_LARGE", {});
    if (folder.isEmpty())
        SKIP ("no official weights given");
    const auto v = makeVoice ("Large Voice", 230.0, 3);
    const juce::SharedResourcePointer<networks::NetworkStore> nets;
    voices::FileRenderer::Order o;
    const auto x = test::singer (48000.0, 2.3, 140.0);
    o.input = writeWav ("large.wav", x, 48000.0, 2);
    o.output = scratch().getChildFile ("large result.wav");
    o.setups = nets->setups();
    o.voices[0] = v.forEngine (nets->setups(), nets->revision());
    REQUIRE (o.voices[0] != nullptr);
    o.large = true;
    const auto path = [] (const juce::String& s) { return std::filesystem::path (s.toWideCharPointer()); };
    o.nets = { path (juce::File (ZYGOTE_ORT_LIBRARY).getFullPathName()), path (folder), juce::SystemStats::getEnvironmentVariable ("ZYGOTE_CARD", "-1").getIntValue(), 4 };
    double last = 0.0;
    const auto r = voices::FileRenderer::render (o, [&last] (double at) { last = at; return true; });
    INFO (r.getErrorMessage());
    REQUIRE (r.wasOk());
    CHECK (last > 0.9);
    juce::AudioFormatManager m;
    m.registerBasicFormats();
    const std::unique_ptr<juce::AudioFormatReader> in (m.createReaderFor (o.output));
    REQUIRE (in != nullptr);
    CHECK (in->lengthInSamples == (juce::int64) x.size());
    juce::AudioBuffer<float> b (2, (int) in->lengthInSamples);
    in->read (&b, 0, b.getNumSamples(), 0, true, true);
    CHECK (b.getRMSLevel (0, 0, b.getNumSamples()) > 0.01f);
    CHECK (b.getMagnitude (0, b.getNumSamples()) < 4.0f);
    // Stopped half way: no file, and it says so.
    o.output = scratch().getChildFile ("large stopped.wav");
    CHECK (voices::FileRenderer::render (o, [] (double at) { return at < 0.5; }).getErrorMessage() == "Stopped.");
    CHECK_FALSE (o.output.existsAsFile());
}

TEST_CASE ("Without networks for the light engine a voice is made of its recordings alone", "[voices][natural]")
{
    const auto before = networks::NetworkStore::sourceOverride();
    networks::NetworkStore::sourceOverride() = [] { return std::vector<std::pair<juce::String, juce::MemoryBlock>> {}; };
    const networks::NetworkStore none;
    networks::NetworkStore::sourceOverride() = before;
    REQUIRE_FALSE (none.ready());
    voices::VoiceMaker::Order o;
    const auto make = [&] { return voices::VoiceMaker::make (o, none, [] (double, const juce::String&) { return true; }); };
    o.files = { writeWav ("recordings only.wav", test::singer (44100.0, 4.0, 230.0, 3, 1.12), 44100.0) };
    o.voice.name = "Recordings only";
    o.voice.consent.confirmed = true;
    o.target = scratch().getChildFile ("Recordings only").withFileExtension (voices::VoiceFile::kExtension);
    const auto r = make();
    INFO (r.getErrorMessage());
    REQUIRE (r.wasOk());
    voices::VoiceFile v;
    REQUIRE (voices::VoiceFile::read (o.target, v).wasOk());
    CHECK (v.recordings.size() == 1);
    CHECK (v.recordings[0].flac.getSize() > 10000);
    CHECK (v.report.voicedSeconds > 2.0);
    CHECK (std::abs (v.report.medianHz - 230.0) < 40.0);
    CHECK (v.report.lowestHz < v.report.highestHz);
    CHECK (v.report.advice.size() > 0);
    const juce::SharedResourcePointer<networks::NetworkStore> nets;
    CHECK (v.forEngine (nets->setups(), nets->revision()) == nullptr); // the light engine cannot use it
    o.files = { writeWav ("silence.wav", std::vector<float> (88200, 0.0f), 44100.0) };
    CHECK (make().failed());
}

TEST_CASE ("The natural engine wants its networks and the recordings of a voice", "[file][natural]")
{
    const auto v = makeVoice ("Natural Voice", 230.0, 3);
    const juce::SharedResourcePointer<networks::NetworkStore> nets;
    voices::FileRenderer::Order o;
    const auto x = test::singer (48000.0, 2.3, 140.0);
    o.input = writeWav ("natural.wav", x, 48000.0, 2);
    o.output = scratch().getChildFile ("natural result.wav");
    o.setups = nets->setups();
    o.natural = scratch().getChildFile ("natural").withFileExtension (voices::VoiceFile::kExtension);
    REQUIRE (v.write (o.natural, false).wasOk()); // without its recordings
    const auto path = [] (const juce::String& s) { return std::filesystem::path (s.toWideCharPointer()); };
    const auto folder = juce::SystemStats::getEnvironmentVariable ("ZYGOTE_NATURAL", {});
    o.nets = { path (juce::File (ZYGOTE_ORT_LIBRARY).getFullPathName()), path (folder.isEmpty() ? "no such folder" : folder), juce::SystemStats::getEnvironmentVariable ("ZYGOTE_CARD", "-1").getIntValue(), 4 };
    const auto run = [&o] { return voices::FileRenderer::render (o, [] (double) { return true; }); };
    CHECK (run().getErrorMessage().contains ("without its recordings"));
    REQUIRE (v.write (o.natural, true).wasOk());
    if (folder.isEmpty())
    {
        CHECK (run().getErrorMessage().contains ("not installed"));
        o.natural = juce::File();
        o.himself = true;
        CHECK (run().getErrorMessage().contains ("not installed"));
        CHECK_FALSE (o.output.existsAsFile());
        return;
    }
    // With the networks at hand only: ZYGOTE_NATURAL = folder with all of them, ZYGOTE_CARD = number of a graphics card.
    if (GENERATE (false, true)) // and mended by its own voice
    {
        o.natural = juce::File();
        o.himself = true;
        o.parameters.set (Param::ConvertOn, 0.0);
        o.parameters.set (Param::RestoreOn, 1.0);
    }
    const auto r = run();
    INFO (r.getErrorMessage());
    REQUIRE (r.wasOk());
    juce::AudioFormatManager m;
    m.registerBasicFormats();
    const std::unique_ptr<juce::AudioFormatReader> in (m.createReaderFor (o.output));
    REQUIRE (in != nullptr);
    CHECK (in->lengthInSamples == (juce::int64) x.size());
    juce::AudioBuffer<float> b (2, (int) in->lengthInSamples);
    in->read (&b, 0, b.getNumSamples(), 0, true, true);
    CHECK (b.getRMSLevel (0, 0, b.getNumSamples()) > 0.01f);
    CHECK (b.getMagnitude (0, b.getNumSamples()) < 4.0f);
}

TEST_CASE ("Live the natural engine takes over when it is ready, and everything comes when it was promised", "[processor][natural]")
{
    using Natural = voices::LiveNatural::State;
    CHECK ((voices::LiveNatural::roomier (0.0) == 0.05 && voices::LiveNatural::roomier (0.175) == 0.2 && voices::LiveNatural::roomier (0.8) == 0.8)); // where the time was not enough there is more of it from the next time on
    const auto folder = scratch().getChildFile ("Echo");
    test::installEcho (std::filesystem::path (folder.getFullPathName().toWideCharPointer()));
    networks::LargeStore::setPlaces (folder, juce::File (ZYGOTE_ORT_LIBRARY));
    const auto v = makeVoice ("Echo Voice", 230.0, 3);
    constexpr double fs = 48000.0;
    const auto set = [] (ZygoteVoiceProcessor& p, Param which, double value) {
        auto* r = p.getValueTreeState().getParameter (voice::paramInfo (which).id);
        r->setValueNotifyingHost (r->convertTo0to1 ((float) value));
    };
    const auto tick = [] (ZygoteVoiceProcessor& p) {
        p.tick();
        juce::Thread::sleep (300); // the thread that opens the networks has heard of it
    };
    const auto through = [] (ZygoteVoiceProcessor& p, const std::vector<float>& x) {
        const int late = p.getLatencySamples();
        auto padded = x;
        padded.resize (x.size() + (std::size_t) late, 0.0f);
        auto b = stereo (padded);
        play (p, b, 480);
        CHECK (p.getLatencySamples() == late);
        return std::vector<float> (b.getReadPointer (0) + late, b.getReadPointer (0) + b.getNumSamples());
    };

    SECTION ("another voice")
    {
        ZygoteVoiceProcessor p;
        p.getLargeStore().setCard (-1);
        p.setNonRealtime (true); // a host that renders a file: the first sample has to be right
        p.chooseVoice (Slot::TargetA, v.id);
        p.prepareToPlay (fs, 480);
        INFO (p.getNaturalState().problem);
        REQUIRE (p.wantsNatural());
        REQUIRE (p.getNaturalState().what == Natural::Working);
        const int late = p.getLatencySamples();
        CHECK (late > (int) (0.49 * fs));
        CHECK (late < (int) (1.5 * fs));
        const auto x = test::bursts (fs, 14.0, false);
        const auto y = through (p, x);
        CHECK (std::abs (test::laterBy (x, y, fs, 1.0)) < 0.0101);
        CHECK (p.usualPitch() > 0.0);
        // The performer is known in the next session.
        juce::MemoryBlock saved;
        p.getStateInformation (saved);
        ZygoteVoiceProcessor q;
        q.setStateInformation (saved.getData(), (int) saved.getSize());
        CHECK (std::abs (q.usualPitch() - p.usualPitch()) < 0.1);
        // The light engine, and back: the host hears of another latency, and nothing clicks.
        set (p, Param::Quality, 1);
        tick (p);
        const auto silence = std::vector<float> (4800, 0.0f);
        auto b = stereo (silence);
        play (p, b, 480);
        tick (p);
        CHECK_FALSE (p.wantsNatural());
        CHECK (p.getLatencySamples() < (int) (0.2 * fs));
        set (p, Param::Quality, 4);
        tick (p);
        CHECK (p.wantsNatural());
        play (p, b, 480); // waits for it
        CHECK (p.getNaturalState().what == Natural::Working);
    }
    SECTION ("his own voice, mended, as soon as it is known")
    {
        ZygoteVoiceProcessor p;
        p.getLargeStore().setCard (-1);
        p.setNonRealtime (true);
        set (p, Param::RestoreOn, 1);
        p.prepareToPlay (fs, 480);
        REQUIRE (p.wantsNatural());
        tick (p);
        CHECK (p.getNaturalState().what == Natural::Listening);
        const auto x = test::bursts (fs, 40.0, false);
        const auto y = through (p, x);
        CHECK (p.getNaturalState().what == Natural::Working);
        const auto part = [&] (double from, double to) { // before, and after one engine has given way to the other
            const auto cut = [&] (const std::vector<float>& s) { return std::vector<float> (s.begin() + (std::ptrdiff_t) (from * fs), s.begin() + (std::ptrdiff_t) (to * fs)); };
            return test::laterBy (cut (x), cut (y), fs, 0.0);
        };
        CHECK (std::abs (part (1.0, 9.0)) < 0.0101);
        CHECK (std::abs (part (25.0, 39.0)) < 0.0101);
        p.learnProfileAgain();
        tick (p);
        CHECK (p.getNaturalState().what == Natural::Listening);
    }
    SECTION ("without its networks the light engine goes on, and it is said why")
    {
        REQUIRE (folder.getChildFile ("live.weights").deleteFile());
        ZygoteVoiceProcessor p;
        p.getLargeStore().setCard (-1);
        p.chooseVoice (Slot::TargetA, v.id);
        p.prepareToPlay (fs, 480);
        CHECK (p.wantsNatural());
        CHECK (p.getNaturalState().what == Natural::Failed);
        CHECK (p.getNaturalState().problem.contains ("networks"));
        CHECK (p.getLatencySamples() < (int) (0.2 * fs));
    }
    networks::LargeStore::setPlaces (scratch().getChildFile ("Networks"), juce::File (ZYGOTE_ORT_LIBRARY));
}

TEST_CASE ("A voice of RVC, live and for files", "[processor][file][rvc]")
{
    using Live = voices::LiveNatural::State;
    using Store = networks::LargeStore;
    CHECK ((voices::LiveNatural::roomier (0.0, true) == 0.008 && voices::LiveNatural::roomier (0.026, true) == 0.031));
    const auto folder = scratch().getChildFile ("RvcEcho");
    const auto home = std::filesystem::path (folder.getFullPathName().toWideCharPointer());
    test::installRvcEcho (home);
    Store::setPlaces (folder, juce::File (ZYGOTE_ORT_LIBRARY), true);
    constexpr double fs = 48000.0;
    const auto set = [] (ZygoteVoiceProcessor& p, Param which, double value) {
        auto* r = p.getValueTreeState().getParameter (voice::paramInfo (which).id);
        r->setValueNotifyingHost (r->convertTo0to1 ((float) value));
    };
    const auto settle = [] (ZygoteVoiceProcessor& p) {
        for (int k = 0; k < 400; ++k)
        {
            p.tick();
            juce::Thread::sleep (10);
            if (k > 40 && p.getNaturalState().what != Live::Opening)
                break;
        }
        p.tick();
    };

    SECTION ("everything comes when it was promised, as high as it was asked for")
    {
        ZygoteVoiceProcessor p;
        p.getLargeStore().setCard (-1);
        REQUIRE (p.getLargeStore().voices().size() == 1);
        REQUIRE (p.getRvcVoice().has_value()); // a new instance begins with the last one
        CHECK (p.getRvcVoice()->about() == "Version 2, 48 kHz, HiFi-GAN, 7 epochs, 2 speakers");
        p.setNonRealtime (true);
        set (p, Param::Quality, (double) voice::Quality::Rvc);
        set (p, Param::RvcPitch, 12.0);
        const double chunk = GENERATE (0.0, 50.0, 250.0);
        set (p, Param::RvcChunk, chunk);
        p.prepareToPlay (fs, 480);
        INFO (p.getNaturalState().problem);
        REQUIRE (p.wantsRvc());
        REQUIRE (p.getNaturalState().what == Live::Working);
        const int late = p.getLatencySamples();
        CHECK (late < (int) ((0.94 + 0.001 * (chunk < 20.0 ? 1000.0 : chunk)) * fs)); // the chunk (a second at first, on a processor), half a tenth ahead, and the time for the work
        const auto x = test::bursts (fs, 8.0, false);
        auto padded = x;
        padded.resize (x.size() + (std::size_t) late, 0.0f);
        auto b = stereo (padded);
        play (p, b, 480);
        CHECK (p.getLatencySamples() == late);
        const std::vector<float> y (b.getReadPointer (0) + late, b.getReadPointer (0) + b.getNumSamples());
        CHECK (std::abs (test::laterBy (x, y, fs, 1.0)) < 0.0151);
        CHECK (std::abs (p.movedBy() - 12.0) < 0.01);
        voice::VoiceEngine::Telemetry t;
        REQUIRE (p.readTelemetry (t));
        CHECK (t.voice);
        CHECK_FALSE (t.restoring);
        // The voice is saved with the session, and a session with one that this computer does not have says so.
        juce::MemoryBlock saved;
        p.getStateInformation (saved);
        ZygoteVoiceProcessor q;
        q.chooseRvcVoice ({});
        q.setStateInformation (saved.getData(), (int) saved.getSize());
        CHECK (q.getRvcVoiceId() == "Echo");
        CHECK (q.getRvcVoiceName() == "Echo");
        // Switched off, the original goes through.
        set (p, Param::ConvertOn, 0.0);
        p.tick();
        CHECK_FALSE (p.wantsNatural());
    }
    SECTION ("the shortest chunk that this computer holds is found, and remembered")
    {
        ZygoteVoiceProcessor p;
        p.getLargeStore().setCard (-1);
        set (p, Param::Quality, (double) voice::Quality::Rvc);
        set (p, Param::RvcEar, (double) large::PitchEar::Swift); // the real one, for it is a part of the plug-in
        p.prepareToPlay (fs, 480);
        settle (p);
        INFO (p.getNaturalState().problem);
        REQUIRE (p.getNaturalState().what == Live::Working);
        const int chunk = p.getNaturalState().chunk;
        CHECK (chunk >= 2);
        CHECK (chunk <= 30); // much shorter than what is tried first
        auto some = stereo (std::vector<float> (4800, 0.0f));
        play (p, some, 480);
        p.tick(); // now the host hears of it
        const int late = p.getLatencySamples();
        ZygoteVoiceProcessor q;
        set (q, Param::Quality, (double) voice::Quality::Rvc);
        set (q, Param::RvcEar, (double) large::PitchEar::Swift);
        q.setNonRealtime (true); // a file sounds as late as the performance
        q.prepareToPlay (fs, 480);
        CHECK (q.getLatencySamples() == late);
        const auto x = test::singer (fs, 3.0, 220.0);
        auto b = stereo (x);
        play (q, b, 480);
        voice::VoiceEngine::Telemetry t;
        REQUIRE (q.readTelemetry (t));
        CHECK (std::abs (t.frame.sourceF0 - 220.0) < 8.0);
        // A voice that is added once more, or gets another index, is opened again.
        const auto before = q.getNaturalState().what;
        CHECK (before == Live::Working);
        REQUIRE (folder.getChildFile ("RVC/Echo/kind.txt").setLastModificationTime (juce::Time::getCurrentTime() + juce::RelativeTime::minutes (5)));
        q.tick();
        CHECK (q.getNaturalState().what == Live::Opening);
        // Another size of the host's blocks opens it again with another latency.
        q.prepareToPlay (fs, 2048);
        CHECK (q.getLatencySamples() > late);
    }
    SECTION ("silence stays silence, and what is missing is said")
    {
        ZygoteVoiceProcessor p;
        p.getLargeStore().setCard (-1);
        p.setNonRealtime (true);
        set (p, Param::Quality, (double) voice::Quality::Rvc);
        p.prepareToPlay (fs, 480);
        REQUIRE (p.getNaturalState().what == Live::Working);
        std::vector<float> hiss ((std::size_t) fs);
        for (std::size_t i = 0; i < hiss.size(); ++i)
            hiss[i] = (i % 7 < 3 ? 1.0f : -1.0f) * 1.0e-4f; // 80 dB below full
        auto b = stereo (hiss);
        play (p, b, 480);
        CHECK (b.getMagnitude (0, b.getNumSamples()) < 1.0e-6f);
        set (p, Param::RvcEar, (double) large::PitchEar::Crepe);
        p.tick();
        for (int k = 0; k < 20; ++k)
            p.tick();
        CHECK (p.getNaturalState().what == Live::Failed);
        CHECK (p.getNaturalState().problem.contains ("networks"));
        p.chooseRvcVoice ("somebody else");
        p.tick();
        CHECK_FALSE (p.wantsNatural()); // nobody there: the original goes through
        Store& s = p.getLargeStore();
        s.removeVoice ("nobody");
        CHECK (s.voices().size() == 1);
        // What version 0.1 has laid down of ContentVec is enough for voices of version 2.
        REQUIRE (folder.getChildFile ("contentvec_old.weights").deleteFile());
        const Store again;
        auto v = again.voices().front();
        CHECK (again.lacking (v, Store::Auto, large::PitchEar::Swift, false).empty());
        v.kind.version = 1;
        CHECK (again.lacking (v, Store::Auto, large::PitchEar::Swift, false) == std::vector<int> { 5 });
    }
    SECTION ("whole files, in every format")
    {
        const Store s;
        voices::FileRenderer::Order o;
        const auto x = test::bursts (44100.0, 6.0, false);
        o.input = writeWav ("rvc in.wav", x, 44100.0, 2);
        o.nets = { std::filesystem::path (juce::String (ZYGOTE_ORT_LIBRARY).toWideCharPointer()), home, -1, 4 };
        o.setups = juce::SharedResourcePointer<networks::NetworkStore>()->setups();
        auto r = std::make_shared<voices::FileRenderer::Order::Rvc>();
        r->voice = s.forEngine (s.voices().front(), Store::Auto);
        o.parameters.set (Param::RvcFilePitch, 12.0);
        o.parameters.set (Param::RvcFileEnvelope, 0.0);
        o.parameters.set (Param::OutputGain, -6.0);
        r->follow (o.parameters);
        CHECK (r->settings.semitones == 12.0);
        CHECK (r->settings.index == 0.75);
        CHECK (r->settings.protect == 0.5);
        CHECK (r->settings.ear == large::PitchEar::Rmvpe);
        CHECK (r->settings.envelope == 0.0);
        o.rvc = r;
        o.voiceName = "Echo";
        juce::AudioFormatManager formats;
        formats.registerBasicFormats();
        for (const auto& kind : voices::SoundWriter::kinds())
        {
            o.output = scratch().getChildFile ("rvc out." + kind);
            const auto done = voices::FileRenderer::render (o, [] (double) { return true; });
            INFO (kind << ": " << done.getErrorMessage());
            REQUIRE (done.wasOk());
            CHECK (o.output.getSize() > 10000);
            juce::MemoryBlock bytes;
            REQUIRE (o.output.loadFileAsData (bytes));
            const std::string all (static_cast<const char*> (bytes.getData()), bytes.getSize());
            CHECK (all.find ("AI-converted voice") != std::string::npos); // each of them says so
            if (kind == "m4a")
            {
                CHECK (all.substr (4, 4) == "ftyp");
                continue;
            }
            const std::unique_ptr<juce::AudioFormatReader> in (formats.createReaderFor (o.output));
            REQUIRE (in != nullptr);
            CHECK (in->sampleRate == 44100.0);
            CHECK (std::abs ((double) in->lengthInSamples - (double) x.size()) < (kind == "mp3" ? 5000.0 : 0.5));
            if (kind == "mp3")
                continue;
            juce::AudioBuffer<float> y (2, (int) in->lengthInSamples);
            in->read (&y, 0, y.getNumSamples(), 0, true, true);
            CHECK (std::abs (test::laterBy (x, std::vector<float> (y.getReadPointer (0), y.getReadPointer (0) + y.getNumSamples()), 44100.0, 0.5)) < 0.0101);
            // Volume Envelope at 0: as loud as the original, and then what Output says.
            double a = 0.0, c = 0.0;
            for (int i = 44100; i < 5 * 44100; ++i)
            {
                a += (double) x[(std::size_t) i] * x[(std::size_t) i];
                c += (double) y.getSample (0, i) * y.getSample (0, i);
            }
            CHECK (std::abs (10.0 * std::log10 (c / a) + 6.0) < 1.5);
        }
    }
    Store::setPlaces (scratch().getChildFile ("Networks"), juce::File (ZYGOTE_ORT_LIBRARY));
}

TEST_CASE ("Live, in real time, with the real networks", "[.card]")
{
    // Only with the networks at hand: ZYGOTE_LIVE = their folder, ZYGOTE_CARD = number of the graphics card, ZYGOTE_SAYS and ZYGOTE_VOICE = a performance and a voice, ZYGOTE_OUT = where the result goes, ZYGOTE_SET = "quality=4,restoreOn=1".
    const auto env = [] (const char* name) { return juce::SystemStats::getEnvironmentVariable (name, {}); };
    if (env ("ZYGOTE_LIVE").isEmpty())
        SKIP ("no networks given");
    networks::LargeStore::setPlaces (juce::File (env ("ZYGOTE_LIVE")), juce::File (ZYGOTE_ORT_LIBRARY));
    juce::AudioFormatManager formats;
    formats.registerBasicFormats();
    const auto read = [&formats] (const juce::File& f, double& rate) {
        const std::unique_ptr<juce::AudioFormatReader> r (formats.createReaderFor (f));
        REQUIRE (r != nullptr);
        juce::AudioBuffer<float> b (1, (int) r->lengthInSamples);
        r->read (&b, 0, b.getNumSamples(), 0, true, false);
        rate = r->sampleRate;
        return std::vector<float> (b.getReadPointer (0), b.getReadPointer (0) + b.getNumSamples());
    };
    voices::VoiceMaker::Order o;
    o.files = { juce::File (env ("ZYGOTE_VOICE")) };
    o.voice.name = "Card";
    o.voice.consent.confirmed = true;
    o.target = voices::VoiceLibrary::fileFor (o.voice.name);
    const juce::SharedResourcePointer<networks::NetworkStore> nets;
    REQUIRE (voices::VoiceMaker::make (o, *nets, [] (double, const juce::String&) { return true; }).wasOk());
    voices::VoiceFile v;
    REQUIRE (voices::VoiceFile::read (o.target, v).wasOk());

    double fs = 0.0;
    auto x = read (juce::File (env ("ZYGOTE_SAYS")), fs);
    ZygoteVoiceProcessor p;
    p.getLargeStore().setCard (env ("ZYGOTE_CARD").getIntValue());
    for (const auto& s : juce::StringArray::fromTokens (env ("ZYGOTE_SET"), ",", {}))
        if (auto* r = p.getValueTreeState().getParameter (s.upToFirstOccurrenceOf ("=", false, false)))
            r->setValueNotifyingHost (r->convertTo0to1 (s.fromFirstOccurrenceOf ("=", false, false).getFloatValue()));
    p.chooseVoice (Slot::TargetA, v.id);
    if (env ("ZYGOTE_RVC").isNotEmpty()) // a voice of RVC in its place: a .pth
    {
        auto& s = p.getLargeStore();
        REQUIRE (s.addVoice (juce::File (env ("ZYGOTE_RVC"))));
        while (s.working() >= 0)
            juce::Thread::sleep (20);
        INFO (s.voiceProblem());
        REQUIRE (s.voiceProblem().isEmpty());
        if (env ("ZYGOTE_INDEX").isNotEmpty())
            REQUIRE (s.addIndex (s.lastVoice(), juce::File (env ("ZYGOTE_INDEX"))).wasOk());
        p.chooseRvcVoice (s.lastVoice());
        std::printf ("%s: %s\n", p.getRvcVoiceName().toRawUTF8(), p.getRvcVoice()->about().toRawUTF8());
    }
    const int kBlock = env ("ZYGOTE_BLOCK").isEmpty() ? 480 : env ("ZYGOTE_BLOCK").getIntValue();
    p.prepareToPlay (fs, kBlock);
    using Clock = std::chrono::steady_clock;
    const auto opened = Clock::now();
    using Natural = voices::LiveNatural::State;
    while (p.getNaturalState().what == Natural::Opening && Clock::now() - opened < std::chrono::minutes (3))
    {
        p.tick();
        juce::Thread::sleep (50);
    }
    const double opening = std::chrono::duration<double> (Clock::now() - opened).count();
    {
        juce::AudioBuffer<float> nothing (2, kBlock); // the engine that is at work now says how late it is, and the host hears of it
        nothing.clear();
        juce::MidiBuffer none;
        p.processBlock (nothing, none);
    }
    p.tick();
    INFO (p.getNaturalState().problem);
    REQUIRE (p.getNaturalState().what == Natural::Working);
    const int late = p.getLatencySamples();
    x.resize (x.size() + (std::size_t) late + (std::size_t) kBlock, 0.0f);
    x.resize (x.size() / kBlock * kBlock);
    auto b = stereo (x);
    juce::MidiBuffer midi;
    double longest = 0.0;
    const auto begun = Clock::now();
    for (int at = 0; at < b.getNumSamples(); at += kBlock)
    {
        std::this_thread::sleep_until (begun + std::chrono::duration_cast<Clock::duration> (std::chrono::duration<double> (at / fs)));
        juce::AudioBuffer<float> part (b.getArrayOfWritePointers(), 2, at, kBlock);
        const auto t = Clock::now();
        p.processBlock (part, midi);
        longest = std::max (longest, std::chrono::duration<double> (Clock::now() - t).count());
    }
    const auto s = p.getNaturalState();
    if (s.chunk > 0)
        std::printf ("chunks of %d ms, %.0f ms for the work; ", 10 * s.chunk, 1000.0 * s.allowance);
    std::printf ("opened in %.1f s; latency %.0f ms; works %.0f %% of the time; %.2f s came too late; the longest block of 10 ms took %.2f ms\n", opening, 1000.0 * late / fs, 100.0 * s.load, (double) s.missed / fs, 1000.0 * longest);
    CHECK (s.missed == 0);
    CHECK (longest < 0.005);
    CHECK (p.getLatencySamples() == late);
    if (env ("ZYGOTE_OUT").isNotEmpty())
    {
        const juce::File f (env ("ZYGOTE_OUT"));
        (void) f.deleteFile();
        std::unique_ptr<juce::OutputStream> stream = std::make_unique<juce::FileOutputStream> (f);
        juce::WavAudioFormat wav;
        const auto w = wav.createWriterFor (stream, juce::AudioFormatWriterOptions {}.withSampleRate (fs).withNumChannels (1).withBitsPerSample (24));
        const float* c[] { b.getReadPointer (0) + late };
        REQUIRE (w != nullptr);
        CHECK (w->writeFromFloatArrays (c, 1, b.getNumSamples() - late));
    }
}

TEST_CASE ("A whole file with a real voice of RVC", "[.rvcfile]")
{
    // ZYGOTE_LIVE = folder of the networks, ZYGOTE_CARD, ZYGOTE_RVC = a .pth, ZYGOTE_INDEX = its index, ZYGOTE_SAYS = a recording, ZYGOTE_OUT = where the result goes, ZYGOTE_SET = "rvcFilePitch=12,..".
    const auto env = [] (const char* name) { return juce::SystemStats::getEnvironmentVariable (name, {}); };
    if (env ("ZYGOTE_LIVE").isEmpty())
        SKIP ("no networks given");
    networks::LargeStore::setPlaces (juce::File (env ("ZYGOTE_LIVE")), juce::File (ZYGOTE_ORT_LIBRARY));
    ZygoteVoiceProcessor p;
    auto& s = p.getLargeStore();
    s.setCard (env ("ZYGOTE_CARD").getIntValue());
    REQUIRE (s.addVoice (juce::File (env ("ZYGOTE_RVC"))));
    while (s.working() >= 0)
        juce::Thread::sleep (20);
    INFO (s.voiceProblem());
    REQUIRE (s.voiceProblem().isEmpty());
    if (env ("ZYGOTE_INDEX").isNotEmpty())
        REQUIRE (s.addIndex (s.lastVoice(), juce::File (env ("ZYGOTE_INDEX"))).wasOk());
    for (const auto& one : juce::StringArray::fromTokens (env ("ZYGOTE_SET"), ",", {}))
        if (auto* r = p.getValueTreeState().getParameter (one.upToFirstOccurrenceOf ("=", false, false)))
            r->setValueNotifyingHost (r->convertTo0to1 (one.fromFirstOccurrenceOf ("=", false, false).getFloatValue()));
    voices::FileRenderer::Order o;
    o.input = juce::File (env ("ZYGOTE_SAYS"));
    o.output = juce::File (env ("ZYGOTE_OUT"));
    o.parameters = p.readSettings();
    o.setups = p.getNetworks().setups();
    o.nets = s.setup();
    const auto v = s.findVoice (s.lastVoice());
    REQUIRE (v.has_value());
    CHECK (s.lacking (v, o.parameters.choice (Param::RvcFileEmbedder), (large::PitchEar) o.parameters.choice (Param::RvcFileEar), o.parameters.choice (Param::RvcFileCleanup) == 2).empty());
    auto r = std::make_shared<voices::FileRenderer::Order::Rvc>();
    r->voice = s.forEngine (*v, o.parameters.choice (Param::RvcFileEmbedder));
    r->follow (o.parameters);
    o.rvc = r;
    const auto begun = juce::Time::getMillisecondCounterHiRes();
    const auto done = voices::FileRenderer::render (o, [] (double) { return true; });
    INFO (done.getErrorMessage());
    REQUIRE (done.wasOk());
    std::printf ("%s in %.1f s\n", o.output.getFileName().toRawUTF8(), 0.001 * (juce::Time::getMillisecondCounterHiRes() - begun));
}

TEST_CASE ("The networks are loaded, laid down and tried, the way everybody does it", "[.install]")
{
    // ZYGOTE_TO = the folder where they shall lie. ZYGOTE_FROM = "walker=<file>;bigvgan=<file>;..", official files that are at hand; what is not named there is loaded from its page (gigabytes).
    const auto env = [] (const char* name) { return juce::SystemStats::getEnvironmentVariable (name, {}); };
    if (env ("ZYGOTE_TO").isEmpty())
        SKIP ("no folder given");
    using Store = networks::LargeStore;
    Store::setPlaces (juce::File (env ("ZYGOTE_TO")), juce::File (ZYGOTE_ORT_LIBRARY));
    Store s;
    const auto wait = [&s] {
        const auto begun = juce::Time::getMillisecondCounterHiRes();
        for (int k = 0; s.working() >= 0; ++k)
        {
            if (k % 100 == 0)
                std::printf ("%s: %s\n", s.items()[(std::size_t) std::max (0, s.working())].recipe.name.c_str(), s.activity().toRawUTF8());
            std::fflush (stdout);
            juce::Thread::sleep (100);
        }
        std::printf ("%.0f s\n", (juce::Time::getMillisecondCounterHiRes() - begun) / 1000.0);
    };
    for (const auto& w : juce::StringArray::fromTokens (env ("ZYGOTE_FROM"), ";", {}))
        for (int i = 0; i < (int) s.items().size(); ++i)
            if ((s.items()[(std::size_t) i].part.isEmpty() ? juce::String (s.items()[(std::size_t) i].recipe.name) : s.items()[(std::size_t) i].part) == w.upToFirstOccurrenceOf ("=", false, false) && ! s.items()[(std::size_t) i].installed)
            {
                REQUIRE (s.install (i, juce::File (w.fromFirstOccurrenceOf ("=", false, false))));
                wait();
                INFO (s.items()[(std::size_t) i].title << ": " << s.items()[(std::size_t) i].problem);
                CHECK (s.items()[(std::size_t) i].problem.isEmpty());
                CHECK (s.items()[(std::size_t) i].installed);
            }
    const auto engine = env ("ZYGOTE_ENGINE").isEmpty() ? Store::Natural : (Store::Engine) env ("ZYGOTE_ENGINE").getIntValue(); // 2: voices of RVC
    if (env ("ZYGOTE_ONLY").isEmpty() && ! s.missing (engine).empty())
    {
        REQUIRE (s.downloadAll (engine));
        wait();
    }
    for (const auto& i : s.items())
    {
        INFO (i.title << ": " << i.problem);
        CHECK (i.problem.isEmpty());
        const int role = i.role[(std::size_t) engine];
        CHECK ((i.installed || role == 0 || role == 3 || env ("ZYGOTE_ONLY").isNotEmpty()));
    }
    if (env ("ZYGOTE_ONLY").isNotEmpty())
        return;
    s.setEngine (engine);
    CHECK (s.ready());
    if (engine != Store::Natural)
        return;
    CHECK (s.canWrite());
    CHECK (s.canWorkLive (false));
    CHECK (s.canWorkLive (true));
}

TEST_CASE ("The editor opens, shows every page and closes", "[editor]")
{
    ZygoteVoiceProcessor p;
    p.getLargeStore().setEngine (GENERATE (networks::LargeStore::Light, networks::LargeStore::Large, networks::LargeStore::Rvc, networks::LargeStore::Natural)); // the page for files in all its forms
    p.prepareToPlay (48000.0, 512);
    const std::unique_ptr<juce::AudioProcessorEditor> e (p.createEditor());
    auto* v = dynamic_cast<ZygoteVoiceEditor*> (e.get());
    REQUIRE (v != nullptr);
    for (int i = 0; i < (int) ZygoteVoiceEditor::View::Count; ++i)
    {
        v->showView ((ZygoteVoiceEditor::View) i);
        for (int k = 0; k < 7; ++k)
            v->refreshFromProcessor();
        const auto image = v->createComponentSnapshot (v->getLocalBounds(), true, 0.5f);
        CHECK (image.isValid());
    }
}

TEST_CASE ("Factory presets load, stay in range and sound", "[presets]")
{
    const auto v = makeVoice ("Preset Voice", 230.0, 3);
    ZygoteVoiceProcessor p;
    p.prepareToPlay (48000.0, 512);
    p.getLibrary().refresh();
    for (const auto slot : { Slot::TargetA, Slot::TargetB, Slot::Second })
        p.chooseVoice (slot, v.id);
    auto& m = p.getPresetManager();
    const auto x = test::singer (48000.0, 0.5, 140.0);
    int factory = 0;
    juce::StringArray names, categories;
    for (int i = 0; i < (int) m.getPresets().size(); ++i)
    {
        const auto info = m.getPresets()[(std::size_t) i];
        if (! info.factory)
            continue;
        ++factory;
        INFO (info.name);
        names.add (info.name);
        categories.addIfNotAlreadyThere (info.category);
        CHECK (info.description.length() > 10);
        CHECK (info.limitations.length() > 10);
        const auto quality = p.readSettings().get (Param::Quality);
        REQUIRE (m.load (i));
        CHECK (m.getCurrentName() == info.name);
        CHECK (p.readSettings().get (Param::Quality) == quality); // latency belongs to the project, not to the sound
        // Every value of the file has arrived.
        juce::var root;
        REQUIRE (juce::JSON::parse (info.json, root).wasOk());
        const auto s = p.readSettings();
        for (const auto& e : root["parameters"].getDynamicObject()->getProperties())
        {
            const auto id = voice::findParam (e.name.toString().toStdString());
            REQUIRE ((int) id < voice::kNumParams);
            if (e.value.isString())
                CHECK (params::valueText (id, (float) s.get (id)) == e.value.toString());
            else
                CHECK (std::abs (s.get (id) - (double) e.value) < 0.011 * std::max (1.0, std::abs ((double) e.value)));
        }
        auto b = stereo (x);
        play (p, b, 512);
        float peak = 0.0f;
        for (int k = 0; k < b.getNumSamples(); ++k)
            peak = std::isfinite (b.getSample (0, k)) ? std::max (peak, std::abs (b.getSample (0, k))) : 1.0e9f;
        CHECK (peak < 20.0f);
        CHECK (peak > 1.0e-4f);
    }
    CHECK (factory >= 150);
    CHECK (categories.size() >= 12);
    names.removeDuplicates (true);
    CHECK (names.size() == factory);
    // A build without the light engine shows only what the natural one follows.
    m.showOnly ([] (const juce::String& id) { return voices::LiveNatural::usesForFiles (voice::findParam (id.toStdString())); });
    CHECK (m.getPresets().size() >= 30);
    CHECK ((int) m.getPresets().size() < factory / 2);
    for (const auto& info : m.getPresets())
    {
        const auto root = juce::JSON::parse (info.json);
        for (const auto& e : root["parameters"].getDynamicObject()->getProperties())
        {
            INFO (info.name << ": " << e.name.toString());
            CHECK (voices::LiveNatural::usesForFiles (voice::findParam (e.name.toString().toStdString())));
        }
    }
}

int main (int argc, char* argv[])
{
    const juce::ScopedJuceInitialiser_GUI gui;
    scratch() = juce::File::getSpecialLocation (juce::File::tempDirectory).getChildFile ("zygote_voice_tests_" + juce::String::toHexString (juce::Random::getSystemRandom().nextInt()));
    (void) scratch().createDirectory();
    voices::VoiceLibrary::setFolderOverride (scratch().getChildFile ("Voices"));
    presets::PresetManager::setRootDirectoryOverride (scratch().getChildFile ("Presets"));
    networks::NetworkStore::sourceOverride() = randomNetworks;
    networks::LargeStore::setPlaces (scratch().getChildFile ("Networks"), juce::File (ZYGOTE_ORT_LIBRARY));
    const int result = Catch::Session().run (argc, argv);
    (void) scratch().deleteRecursively();
    return result;
}
