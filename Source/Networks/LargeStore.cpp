#include "Networks/LargeStore.h"

#include "Large/NaturalLive.h"
#include "Large/Scribe.h"
#include "Large/Sha256.h"

#include <ZygoteVoiceLarge.h>

namespace zygote::networks
{
namespace
{
struct Places
{
    juce::File folder, library;
    bool trusting = false;
};
Places& places()
{
    static Places p;
    return p;
}

/** Further graphs for the weights of a network, for chunks of other lengths: "live.24.12.onnx". */
juce::StringArray graphsBeside (const juce::String& name)
{
    juce::StringArray out;
    for (int i = 0; i < ZygoteVoiceLarge::namedResourceListSize; ++i)
        if (const juce::String f = ZygoteVoiceLarge::getNamedResourceOriginalFilename (ZygoteVoiceLarge::namedResourceList[i]); f.startsWith (name + ".") && f.endsWith (".onnx") && f != name + ".onnx" && f != name + ".card.onnx")
            out.add (f);
    return out;
}

/** A file of Models/large that is part of the plug-in. */
juce::MemoryBlock resource (const juce::String& name)
{
    for (int i = 0; i < ZygoteVoiceLarge::namedResourceListSize; ++i)
        if (name == ZygoteVoiceLarge::getNamedResourceOriginalFilename (ZygoteVoiceLarge::namedResourceList[i]))
        {
            int size = 0;
            const char* data = ZygoteVoiceLarge::getNamedResource (ZygoteVoiceLarge::namedResourceList[i], size);
            return { data, (std::size_t) size };
        }
    return {};
}
std::filesystem::path pathOf (const juce::File& f) { return std::filesystem::path (f.getFullPathName().toWideCharPointer()); }

/** A graph or a table for voices of RVC: 28 of them, packed. */
std::string rvcPart (const std::string& name)
{
    static const auto packed = resource ("rvc.zip");
    juce::MemoryInputStream in (packed, false);
    juce::ZipFile zip (in);
    juce::MemoryBlock b;
    if (const int i = zip.getIndexOfFileName (juce::String (name)); i >= 0)
        if (const std::unique_ptr<juce::InputStream> s (zip.createStreamForEntry (i)); s != nullptr)
            s->readIntoMemoryBlock (b);
    return { static_cast<const char*> (b.getData()), b.getSize() };
}

constexpr const char* kEar = "contentvec"; // the name of everybody who hears for a voice of RVC, each in a folder of his own
constexpr const char* kSwift = "swiftf0.onnx"; // so small that it comes with the plug-in, numbers and all
constexpr const char* kEmbedders[] = { "", "", "spin", "spin_v2", "hubert_zh", "hubert_ja", "hubert_ko", "custom" }; // in the order of LargeStore::Embedder

juce::File homeOf (const juce::File& all, const LargeStore::Item& i) { return i.home.isEmpty() ? all : all.getChildFile (i.home); }
juce::String homeOfEmbedder (int e) { return e < LargeStore::Spin ? juce::String() : "Embedders/" + juce::String (kEmbedders[juce::jlimit (0, 7, e)]); }

/** DeepFilterNet3 comes as an archive of three finished graphs with their numbers inside. */
large::Recipe speechCleaner()
{
    large::Recipe r;
    r.name = large::kSpeechCleaner;
    r.file = "DeepFilterNet3_onnx.tar.gz";
    r.page = "https://github.com/Rikorose/DeepFilterNet";
    r.url = "https://raw.githubusercontent.com/Rikorose/DeepFilterNet/d375b2d8309e0935d165700c91da9de862a99c31/models/DeepFilterNet3_onnx.tar.gz";
    r.sha256 = "c94d91f70911001c946e0fabb4aa9adc37045f45a03b56008cb0c8244cb63616";
    r.licence = "MIT or Apache-2.0";
    r.bytes = 7983136;
    r.size = 16u << 20;
    return r;
}
constexpr const char* kSpeechGraphs[] = { "enc.onnx", "erb_dec.onnx", "df_dec.onnx" };
} // namespace

namespace
{
juce::File inDocuments() { return juce::File::getSpecialLocation (juce::File::userDocumentsDirectory).getChildFile ("ZYGOTE VOICE").getChildFile ("Networks"); }
} // namespace

juce::File LargeStore::besides (const juce::File& executable)
{
    const auto bundle = executable.getParentDirectory().getParentDirectory().getParentDirectory(); // ZYGOTE VOICE.vst3/Contents/x86_64-win/ZYGOTE VOICE.vst3
    const auto f = bundle.getSiblingFile ("Networks");
    if (! bundle.hasFileExtension ("vst3") || ! f.isDirectory())
        return {};
    bool ours = f.getNumberOfChildFiles (juce::File::findFilesAndDirectories) == 0 || f.getChildFile (kSwift).existsAsFile();
    for (int i = 0; i < ZygoteVoiceLarge::namedResourceListSize && ! ours; ++i)
        if (const juce::String name = ZygoteVoiceLarge::getNamedResourceOriginalFilename (ZygoteVoiceLarge::namedResourceList[i]); name.endsWith (".txt"))
            ours = f.getChildFile (name).existsAsFile();
    return ours ? f : juce::File();
}

juce::File LargeStore::folder()
{
    if (places().folder != juce::File())
        return places().folder;
    static const auto beside = besides (juce::File::getSpecialLocation (juce::File::currentExecutableFile));
    return beside != juce::File() ? beside : inDocuments();
}

juce::File LargeStore::home()
{
    if (places().folder != juce::File())
        return places().folder;
    static const bool writable = ! folder().isDirectory() || folder().hasWriteAccess();
    return writable ? folder() : inDocuments();
}
juce::File LargeStore::library() { return places().library != juce::File() ? places().library : juce::File::getSpecialLocation (juce::File::currentExecutableFile).getSiblingFile ("onnxruntime.dll"); }
void LargeStore::setPlaces (const juce::File& f, const juce::File& l, bool trusting) { places() = { f, l, trusting }; }
bool LargeStore::isFromThatFile (const large::Recipe& r, const juce::File& home)
{
    const auto table = large::Recipe::read (r.name, home.getChildFile (juce::String (r.name) + ".txt").loadFileAsString().toStdString());
    return table && table->sha256 == r.sha256 && table->size == r.size && table->pieces == r.pieces;
}
juce::MemoryBlock LargeStore::partOfThePlugin (const juce::String& file) { return resource (file); }

LargeStore::LargeStore() : Thread ("ZYGOTE VOICE networks")
{
    struct Known
    {
        const char *name, *title, *purpose;
        int large, rvc, natural;
        std::vector<const char*> more;
    };
    static const Known all[] = { { "walker", "The natural voice", "Hears what is said and how, and says it in the voice of the recordings, from noise to sound. Seed-VC, taught Italian and singing by us; Whisper; CAMPPlus.", 0, 0, 2,
                                   { "guide", "whisper", "campplus", "restorer", "restorer_guide", "restorer_ear", "restorer_told", "doctor" } }, // the last ones: a twin that has learnt to mend bad recordings and an ear of its own, and who says what is ruined in them
                                 { "bigvgan", "BigVGAN v2 (NVIDIA)", "Turns the picture of the new voice into sound. Nothing of your waveform is left.", 2, 0, 2, {} },
                                 { "rmvpe", "RMVPE", "Hears the pitch: fewer wrong octaves in creaky or damaged recordings. The natural voice and voices of RVC were trained with it.", 1, 2, 2, {} },
                                 { "scribe_ear", "Whisper large v3 (OpenAI)", "Writes down what is said, so that the restoration knows the words. You can correct them before you convert. The largest and best of its family.", 0, 0, 1, { "scribe_open", "scribe_hand" } },
                                 { "live", "The natural voice, live", "The same voice while you speak or sing (Quality: Natural), and the restoration: networks of ours that have learnt to work a moment at a time, and an ear that hears that way.", 0, 0, 1,
                                   { "live_restorer", "quick", "quick_restorer" } },
                                 { "contentvec", "ContentVec", "Hears what is said, the way nearly all voices of RVC and Applio have learnt to.", 0, 2, 0, { "contentvec_old" } },
                                 { "fcpe", "FCPE", "Hears the pitch in no time: what Applio takes for the live signal.", 0, 2, 0, {} },
                                 { "crepe", "CREPE", "Hears the pitch, slowly: one more to choose from, live and for files.", 0, 3, 0, {} },
                                 { "spin", "Spin", "Hears what is said, for voices that were trained with it (Embedder in Applio).", 0, 3, 0, {} },
                                 { "spin_v2", "Spin v2", "Hears what is said, for voices that were trained with it (Embedder in Applio).", 0, 3, 0, {} },
                                 { "hubert_zh", "Chinese HuBERT", "Hears what is said, for voices that were trained with chinese-hubert-base.", 0, 3, 0, {} },
                                 { "hubert_ja", "Japanese HuBERT", "Hears what is said, for voices that were trained with japanese-hubert-base.", 0, 3, 0, {} },
                                 { "hubert_ko", "Korean HuBERT", "Hears what is said, for voices that were trained with korean-hubert-base.", 0, 3, 0, {} } };
    const auto recipeOf = [] (const char* name) { return large::Recipe::read (name, resource (juce::String (name) + ".txt").toString().toStdString()); };
    for (const auto& k : all)
        if (auto r = recipeOf (k.name))
        {
            Item i;
            i.mayDownload = r->licence.rfind ("none stated", 0) != 0 && r->url.rfind ("https://", 0) == 0;
            for (const auto* n : k.more)
                if (auto m = recipeOf (n); m && m->sha256 == r->sha256)
                    i.more.push_back (std::move (*m));
            i.recipe = std::move (*r);
            i.part = k.name;
            for (int e = Spin; e < Custom; ++e)
                if (i.part == kEmbedders[e])
                {
                    i.home = homeOfEmbedder (e);
                    i.recipe.name = kEar;
                }
            i.title = k.title;
            i.purpose = k.purpose;
            i.role = { 0, k.large, k.rvc, k.natural };
            list.push_back (std::move (i));
        }
    {
        Item i;
        i.recipe = speechCleaner();
        i.part = large::kSpeechCleaner;
        i.title = "DeepFilterNet3";
        i.purpose = "Takes the noise out of a file before it is converted (Audio Cleanup: Speech). It knows speech; music and held notes may suffer.";
        i.role = { 0, 0, 3, 0 };
        i.mayDownload = true;
        list.push_back (std::move (i));
    }
    juce::PropertiesFile::Options o;
    o.applicationName = "settings";
    o.filenameSuffix = ".xml";
    o.millisecondsBeforeSaving = 500;
    settings = std::make_unique<juce::PropertiesFile> (home().getChildFile ("settings.xml"), o);
    found = large::Runtime::cards();
    look();
}

LargeStore::~LargeStore() { stopThread (30000); }

/** The graphs are the plug-in's own and change with it; the numbers, gigabytes, stay where they are. So a newer version that finds the right numbers puts its own graphs beside them. Otherwise it would work with those of
    the older one, or without what it has learnt to do since: the live engine would be too slow without its lighter vocoder, and nobody would know why. */
void LargeStore::renewGraphs()
{
    // Whether the graphs in the folder are those of this very build is only looked at closely when they were last put there by another one.
    static const auto mine = [] {
        std::uint64_t h = 14695981039346656037ull;
        for (int i = 0; i < ZygoteVoiceLarge::namedResourceListSize; ++i)
        {
            int size = 0;
            const char* data = ZygoteVoiceLarge::getNamedResource (ZygoteVoiceLarge::namedResourceList[i], size);
            for (int at = 0; at + 8 <= size; at += 8)
            {
                std::uint64_t v = 0;
                std::memcpy (&v, data + at, 8);
                h = (h ^ v) * 1099511628211ull;
            }
            h = (h ^ (std::uint64_t) size) * 1099511628211ull;
        }
        return juce::String::toHexString ((juce::int64) h);
    }();
    const bool closely = settings->getValue ("graphs") != mine;
    bool good = true;
    const auto put = [&] (const juce::File& there, const juce::MemoryBlock& data) {
        juce::MemoryBlock old;
        if (! data.isEmpty() && ((std::size_t) there.getSize() != data.getSize() || (closely && ! (there.loadFileAsData (old) && old == data))))
            good = there.replaceWithData (data.getData(), data.getSize()) && good;
    };
    const auto renew = [&] (const large::Recipe& r, const juce::File& home, const juce::String& part) {
        const auto name = juce::String (r.name);
        if ((std::uint64_t) home.getChildFile (name + ".weights").getSize() != r.size || ! isFromThatFile (r, home))
            return;
        auto files = graphsBeside (name);
        files.addArray ({ name + ".onnx", name + ".card.onnx" });
        for (const auto& f : files)
            put (home.getChildFile (f), resource (f));
        put (home.getChildFile (name + ".check"), resource (part + ".check"));
    };
    for (const auto& i : list)
    {
        renew (i.recipe, homeOf (folder(), i), i.part);
        for (const auto& m : i.more)
            renew (m, folder(), m.name);
    }
    if (const auto own = home().getChildFile (homeOfEmbedder (Custom)); own.getChildFile (juce::String (kEar) + ".weights").existsAsFile())
        for (const auto& f : { juce::String (kEar) + ".onnx", juce::String (kEar) + ".live.card.onnx" })
            put (own.getChildFile (f), resource (f));
    if (folder().isDirectory())
        put (folder().getChildFile (kSwift), resource (kSwift));
    if (closely && ! places().trusting)
        for (const auto& f : home().getChildFile ("RVC").findChildFiles (juce::File::findDirectories, false))
            if (const auto kind = large::RvcKind::read (f.getChildFile ("kind.txt").loadFileAsString().toStdString()))
                good = large::renewRvcGraphs (*kind, pathOf (f), rvcPart) && good;
    if (closely && good && folder().isDirectory())
        settings->setValue ("graphs", mine);
}

void LargeStore::look()
{
    renewGraphs();
    const large::LargeNets nets (setup());
    // Where nobody may write, the graphs of an older version stay beside the right numbers: these networks are not ours then.
    const bool fixed = folder().isDirectory() && ! folder().hasWriteAccess();
    const auto graphsFit = [fixed] (const juce::String& name, const juce::File& home) {
        auto files = graphsBeside (name);
        files.add (name + ".onnx");
        return ! fixed || std::all_of (files.begin(), files.end(), [&home] (const juce::String& f) { return (std::size_t) home.getChildFile (f).getSize() == resource (f).getSize(); });
    };
    const auto there = [&graphsFit] (const large::Recipe& r, const juce::File& home) {
        auto where = large::LargeNets::Setup {};
        where.folder = pathOf (home);
        return large::LargeNets (where).has (r.name.c_str()) && (places().trusting || ((std::uint64_t) home.getChildFile (juce::String (r.name) + ".weights").getSize() == r.size && isFromThatFile (r, home) && graphsFit (r.name, home)));
    };
    for (auto& i : list)
    {
        const bool first = i.recipe.name == large::kSpeechCleaner ? large::hasSpeechCleaner (nets) : there (i.recipe, homeOf (folder(), i));
        i.whole = first && std::all_of (i.more.begin(), i.more.end(), [&there] (const large::Recipe& r) { return there (r, folder()); });
        i.installed = i.part == kEar ? first : i.whole;
    }
    std::vector<Voice> found_;
    for (const auto& f : home().getChildFile ("RVC").findChildFiles (juce::File::findDirectories, false))
        if (const auto info = juce::JSON::parse (f.getChildFile ("voice.json")); info["confirmed"].operator bool())
        {
            Voice v { f.getFileName(), info["name"].toString(), f, {}, false };
            if (const auto kind = large::RvcKind::read (f.getChildFile ("kind.txt").loadFileAsString().toStdString()))
                v.kind = *kind;
            else if (info["graph"].toString().startsWith ("rvc"))
                v.old = true;
            if (v.old || large::RvcNets::isThere ({ v.kind, pathOf (f), {}, {} }))
                found_.push_back (std::move (v));
        }
    std::sort (found_.begin(), found_.end(), [] (const Voice& a, const Voice& b) { return a.name.compareIgnoreCase (b.name) < 0; });
    const juce::ScopedLock l (guard);
    known = std::move (found_);
}

juce::String LargeStore::Voice::about() const
{
    if (old)
        return "Added with version 0.1 of this plug-in: add its .pth once more.";
    using Make = large::RvcKind::Make;
    static constexpr const char* makes[] { "HiFi-GAN", "HiFi-GAN without a pitch", "MRF HiFi-GAN", "RefineGAN" };
    juce::String t = "Version " + juce::String (kind.version) + ", " + juce::String (kind.rate() / 1000) + " kHz, " + makes[(std::size_t) (kind.make == Make::Hifi ? 0 : kind.make == Make::Plain ? 1 : kind.make == Make::Mrf ? 2 : 3)];
    if (! kind.about.empty())
        t << ", " << juce::String::fromUTF8 (kind.about.c_str());
    if (kind.speakers > 1)
        t << ", " << kind.speakers << " speakers";
    return t;
}

std::vector<LargeStore::Voice> LargeStore::voices() const
{
    const juce::ScopedLock l (guard);
    return known;
}

std::optional<LargeStore::Voice> LargeStore::findVoice (const juce::String& id) const
{
    const juce::ScopedLock l (guard);
    for (const auto& v : known)
        if (id.isNotEmpty() && v.id == id)
            return v;
    return std::nullopt;
}

juce::String LargeStore::lastVoice() const
{
    const auto id = settings->getValue ("rvc");
    const juce::ScopedLock l (guard);
    const bool there = std::any_of (known.begin(), known.end(), [&id] (const Voice& v) { return v.id == id; });
    return there ? id : known.empty() ? juce::String() : known.front().id;
}

LargeStore::Embedder LargeStore::embedderOf (const Voice& v, int chosen)
{
    if (v.kind.version == 1) // only ContentVec has the numbers that it listens to
        return ContentVec;
    if (chosen > Auto && chosen <= Custom)
        return (Embedder) chosen;
    static constexpr std::pair<const char*, Embedder> names[] { { "spin", Spin }, { "spin-v2", SpinV2 }, { "chinese-hubert-base", Chinese }, { "japanese-hubert-base", Japanese }, { "korean-hubert-base", Korean }, { "custom", Custom } };
    for (const auto& [name, e] : names)
        if (v.kind.embedder == name)
            return e;
    return ContentVec;
}

large::RvcVoice LargeStore::forEngine (const Voice& v, int embedder) const
{
    const auto who = embedderOf (v, embedder);
    const auto all = who == Custom ? home() : folder();
    const auto its = homeOfEmbedder (who);
    return { v.kind, pathOf (v.folder), v.index().existsAsFile() ? pathOf (v.index()) : std::filesystem::path(), pathOf (its.isEmpty() ? all : all.getChildFile (its)) };
}

bool LargeStore::hasCustomEmbedder() const { return home().getChildFile (homeOfEmbedder (Custom)).getChildFile (juce::String (kEar) + ".weights").existsAsFile(); }

std::vector<int> LargeStore::lacking (const std::optional<Voice>& v, int embedder, large::PitchEar ear, bool cleansSpeech) const
{
    const auto who = embedderOf (v ? *v : Voice {}, embedder);
    std::vector<int> out;
    if (who == Custom && ! hasCustomEmbedder())
        out.push_back (-1);
    const auto want = [&] (const juce::String& part) {
        for (std::size_t i = 0; i < list.size(); ++i)
            if (list[i].part == part && ! (list[i].installed && (list[i].whole || ! v || v->kind.version != 1)))
                return out.push_back ((int) i);
    };
    if (who != Custom)
        want (who == ContentVec ? juce::String (kEar) : juce::String (kEmbedders[who]));
    if (ear != large::PitchEar::Swift && (! v || v->kind.pitch()))
        want (large::fileOf (ear));
    if (cleansSpeech)
        want (large::kSpeechCleaner);
    return out;
}

LargeStore::Pace LargeStore::paceOf (const juce::String& key) const
{
    const auto s = juce::StringArray::fromTokens (settings->getValue ("pace" + key), " ", {});
    return s.size() == 2 ? Pace { juce::jlimit (0, 273, s[0].getIntValue()), juce::jlimit (0.0, 3.0, s[1].getDoubleValue()) } : Pace {};
}
void LargeStore::rememberPace (const juce::String& key, const Pace& p) { settings->setValue ("pace" + key, juce::String (p.chunk) + " " + juce::String (p.allowance, 4)); }

bool LargeStore::ready() const
{
    const auto e = engine();
    return e == Light || (library().existsAsFile() && ! list.empty() && std::all_of (list.begin(), list.end(), [e] (const Item& i) { return i.installed || i.role[(std::size_t) e] != 2; }));
}

bool LargeStore::canWrite() const
{
    const large::LargeNets nets (setup());
    return library().existsAsFile() && folder().getChildFile (large::scribe::kTable).existsAsFile() && std::all_of (std::begin (large::scribe::kNets), std::end (large::scribe::kNets), [&nets] (const char* n) { return nets.has (n); });
}

bool LargeStore::canWorkLive (bool mends) const { return library().existsAsFile() && large::NaturalMoments::isThere (large::LargeNets (setup()), mends); }

int LargeStore::card() const
{
    const int first = found.empty() ? -1 : found.front().index, wantedCard = settings->getIntValue ("card", first);
    const bool there = wantedCard < 0 || std::any_of (found.begin(), found.end(), [wantedCard] (const large::Card& c) { return c.index == wantedCard; });
    return there ? wantedCard : first;
}
void LargeStore::setCard (int index) { settings->setValue ("card", index); }

large::LargeNets::Setup LargeStore::setup() const
{
    return { pathOf (library()), pathOf (folder()), settings != nullptr ? card() : -1, juce::jlimit (1, 8, juce::SystemStats::getNumPhysicalCpus() - 1) };
}

juce::String LargeStore::activity() const
{
    static const char* const steps[] = { "Loading", "Checking the fingerprint and laying the numbers down", "Trying it out" };
    return juce::String (steps[juce::jlimit (0, 2, step.load())]) + "   " + juce::String (juce::roundToInt (100.0 * progress.load())) + " %";
}

bool LargeStore::begin (int item, const juce::File& official)
{
    if (isThreadRunning() || item < 0 || (item >= (int) list.size() && item < kVoice))
        return false;
    given = official;
    at = item;
    step = 0;
    progress = 0.0;
    if (item >= kVoice)
        trouble.clear();
    else
        list[(std::size_t) item].problem.clear();
    startThread (juce::Thread::Priority::low);
    sendChangeMessage();
    return true;
}
bool LargeStore::download (int item) { return item >= 0 && item < (int) list.size() && list[(std::size_t) item].mayDownload && begin (item, {}); }
std::vector<int> LargeStore::missing (Engine e) const
{
    std::vector<int> out;
    for (std::size_t i = 0; i < list.size(); ++i)
        if (const int role = list[i].role[(std::size_t) e]; (role == 1 || role == 2) && ! list[i].installed && list[i].mayDownload)
            out.push_back ((int) i);
    // What does not work without comes first.
    std::stable_sort (out.begin(), out.end(), [this, e] (int a, int b) { return list[(std::size_t) a].role[(std::size_t) e] > list[(std::size_t) b].role[(std::size_t) e]; });
    return out;
}
bool LargeStore::downloadAll (std::vector<int> all)
{
    all.erase (std::remove_if (all.begin(), all.end(), [this] (int i) { return i < 0 || i >= (int) list.size() || list[(std::size_t) i].whole || ! list[(std::size_t) i].mayDownload; }), all.end());
    if (all.empty() || isThreadRunning())
        return false;
    const int first = all.front();
    queue.assign (all.begin() + 1, all.end());
    return begin (first, {});
}
bool LargeStore::install (int item, const juce::File& official) { return official.existsAsFile() && begin (item, official); }

void LargeStore::remove (int item)
{
    if (isThreadRunning() || item < 0 || item >= (int) list.size())
        return;
    const auto drop = [] (const large::Recipe& r, const juce::File& home) {
        for (const char* e : { ".weights", ".onnx", ".txt", ".check", ".card.onnx" })
            (void) home.getChildFile (juce::String (r.name) + e).deleteFile();
        for (const auto& f : graphsBeside (r.name))
            (void) home.getChildFile (f).deleteFile();
    };
    const auto& i = list[(std::size_t) item];
    if (i.recipe.name == large::kSpeechCleaner)
        for (const char* f : kSpeechGraphs)
            (void) folder().getChildFile (large::kSpeechCleaner).getChildFile (f).deleteFile();
    else
        drop (i.recipe, homeOf (folder(), i));
    if (i.recipe.name == large::scribe::kNets[0])
        (void) folder().getChildFile (large::scribe::kTable).deleteFile();
    for (const auto& r : i.more)
        drop (r, folder());
    look();
    sendChangeMessage();
}

bool LargeStore::addVoice (const juce::File& pth) { return pth.existsAsFile() && begin (kVoice, pth); }
bool LargeStore::setCustomEmbedder (const juce::File& file) { return file.existsAsFile() && begin (kEmbedder, file); }

juce::Result LargeStore::addIndex (const juce::String& id, const juce::File& file)
{
    const auto v = findVoice (id);
    if (! v || v->old)
        return juce::Result::fail ("Choose a voice first.");
    auto done = juce::Result::ok();
    std::string error;
    if (file == juce::File())
        (void) v->index().deleteFile();
    else if (large::RvcIndex::read (pathOf (file), v->kind.width(), error) == nullptr)
        return juce::Result::fail (error);
    else if (! file.copyFileTo (v->index()))
        done = juce::Result::fail ("The index could not be copied. Is the voice at work? Then switch the live engine off first.");
    sendChangeMessage();
    return done;
}

void LargeStore::removeVoice (const juce::String& id)
{
    const auto v = findVoice (id);
    if (isThreadRunning() || ! v)
        return;
    for (const char* f : { "words.onnx", "words.card.onnx", "words.weights", "sound.onnx", "sound.card.onnx", "sound.weights", "who.bin", "kind.txt", "voice.index", "voice.json", // and what version 0.1 has left:
                           "rvc32.onnx", "rvc32.weights", "rvc40.onnx", "rvc40.weights", "rvc48.onnx", "rvc48.weights" })
        (void) v->folder.getChildFile (f).deleteFile();
    if (v->folder.getNumberOfChildFiles (juce::File::findFilesAndDirectories) == 0)
        (void) v->folder.deleteFile();
    look();
    sendChangeMessage();
}

juce::Result LargeStore::workVoice()
{
    std::string error;
    const auto kind = large::RvcKind::of (pathOf (given), error);
    if (! kind)
        return juce::Result::fail (error);
    const auto name = given.getFileNameWithoutExtension();
    const auto home = LargeStore::home().getChildFile ("RVC").getChildFile (juce::File::createLegalFileName (name));
    if (const auto r = home.createDirectory(); r.failed())
        return r;
    const auto need = (juce::int64) large::sizeOfRvcVoice (*kind, rvcPart) + (100 << 20);
    if (home.getBytesFreeOnVolume() < need)
        return juce::Result::fail ("The disk needs " + juce::String (need / 1000000) + " MB of free space for this.");
    step = 1;
    if (! large::addRvcVoice (pathOf (given), *kind, pathOf (home), rvcPart, [this] (double p) { progress = p; return ! threadShouldExit(); }, error))
    {
        if (home.getNumberOfChildFiles (juce::File::findFilesAndDirectories) == 0)
            (void) home.deleteFile();
        return juce::Result::fail (error);
    }
    for (const char* f : { "rvc32", "rvc40", "rvc48" }) // version 0.1 kept the voice so
        for (const char* e : { ".onnx", ".weights" })
            (void) home.getChildFile (juce::String (f) + e).deleteFile();
    // Applio leaves the index beside the voice: "added_IVF512_Flat_nprobe_1_name_v2.index", or "name.index". What lies there alone, or has the name of the voice, is taken along.
    auto beside = given.getParentDirectory().findChildFiles (juce::File::findFiles, false, "*.index");
    beside.removeIf ([] (const juce::File& f) { return f.getFileName().startsWithIgnoreCase ("trained_"); });
    const auto stem = name.upToFirstOccurrenceOf ("_", false, false);
    juce::File index;
    for (const auto& f : beside)
        if (beside.size() == 1 || (stem.length() > 1 && f.getFileName().containsIgnoreCase (stem)))
            index = f;
    if (index != juce::File() && large::RvcIndex::read (pathOf (index), kind->width(), error) != nullptr)
        (void) index.copyFileTo (home.getChildFile ("voice.index"));
    auto* o = new juce::DynamicObject();
    o->setProperty ("name", name);
    o->setProperty ("rate", kind->rate());
    o->setProperty ("confirmed", true);
    o->setProperty ("date", juce::Time::getCurrentTime().toISO8601 (true));
    if (! home.getChildFile ("voice.json").replaceWithText (juce::JSON::toString (juce::var (o))))
        return juce::Result::fail ("Nothing can be written to " + home.getFullPathName());
    settings->setValue ("rvc", home.getFileName());
    return juce::Result::ok();
}

/** Nobody knows the fingerprint of what somebody has trained himself: it is taken if all numbers of such a network are in it and it answers in numbers. Its tensors may have any of the names that the official ones have. */
juce::Result LargeStore::workEmbedder()
{
    const auto home = LargeStore::home().getChildFile (homeOfEmbedder (Custom));
    if (const auto r = home.createDirectory(); r.failed())
        return r;
    const auto weights = home.getChildFile (juce::String (kEar) + ".weights"), graph = home.getChildFile (juce::String (kEar) + ".onnx");
    step = 1;
    std::string error, first;
    bool good = false;
    for (const auto& part : { juce::String (kEar), juce::String (kEmbedders[Spin]), juce::String (kEmbedders[Chinese]), juce::String (kEmbedders[Japanese]), juce::String (kEmbedders[Korean]) })
        if (const auto recipe = large::Recipe::read (kEar, resource (part + ".txt").toString().toStdString()); recipe && ! good && ! threadShouldExit())
        {
            good = large::layDown (*recipe, pathOf (given), pathOf (weights), [this] (double p) { progress = p; return ! threadShouldExit(); }, error);
            first = first.empty() ? error : first;
        }
    if (! good)
        return juce::Result::fail ("This is no HuBERT of the usual size (pytorch_model.bin, 12 layers of 768 numbers): " + juce::String (first));
    for (const auto& f : { graph, home.getChildFile (juce::String (kEar) + ".live.card.onnx") })
        if (const auto data = resource (f.getFileName()); ! f.replaceWithData (data.getData(), data.getSize()))
            return juce::Result::fail ("Nothing can be written to " + home.getFullPathName());
    step = 2;
    auto where = setup();
    where.card = -1;
    large::LargeNets nets (where);
    std::vector<large::Array> y;
    std::vector<float> x (16000);
    for (std::size_t i = 0; i < x.size(); ++i)
        x[i] = (float) (0.1 * std::sin (0.05 * (double) i));
    const auto net = nets.open (pathOf (graph), { { "samples", 16000 } }, error);
    if (net == nullptr || ! net->run ({ { { 1, 16000 }, x } }, y, error) || y.empty() || ! std::all_of (y[0].data.begin(), y[0].data.end(), [] (float v) { return std::isfinite (v); }))
    {
        (void) weights.deleteFile();
        return juce::Result::fail (error.empty() ? juce::String ("This network does not answer in numbers.") : juce::String (error));
    }
    return juce::Result::ok();
}

void LargeStore::run()
{
    if (at.load() >= kVoice)
    {
        const auto r = at.load() == kVoice ? workVoice() : workEmbedder();
        trouble = r.failed() ? r.getErrorMessage() : juce::String();
        look();
        sendChangeMessage();
        return;
    }
    for (;;)
    {
        auto& i = list[(std::size_t) at.load()];
        const auto r = work (i);
        i.problem = r.failed() ? r.getErrorMessage() : tired;
        look();
        sendChangeMessage();
        if (r.failed() || queue.empty() || threadShouldExit())
            break;
        given = juce::File();
        step = 0;
        progress = 0.0;
        list[(std::size_t) queue.front()].problem.clear();
        at = queue.front();
        queue.erase (queue.begin());
    }
    queue.clear();
}

juce::Result LargeStore::load (const Item& i, const juce::File& to)
{
    const juce::URL url (juce::String (i.recipe.url));
    int status = 0;
    const auto in = url.createInputStream (juce::URL::InputStreamOptions (juce::URL::ParameterHandling::inAddress).withConnectionTimeoutMs (30000).withNumRedirectsToFollow (8).withStatusCode (&status));
    if (in == nullptr || (status != 0 && status != 200))
        return juce::Result::fail ("The page did not answer" + (status != 0 ? " (code " + juce::String (status) + ")" : juce::String()) + ". Try again later, or load the file in a browser and choose FROM FILE.");
    juce::FileOutputStream out (to);
    if (! out.openedOk())
        return juce::Result::fail ("Nothing can be written to " + to.getParentDirectory().getFullPathName());
    juce::HeapBlock<char> piece (1 << 18);
    std::uint64_t done = 0;
    while (! in->isExhausted())
    {
        const int n = in->read (piece, 1 << 18);
        if (n < 0 || done + (std::uint64_t) std::max (n, 0) > i.recipe.bytes)
            break;
        if (n > 0 && ! out.write (piece, (std::size_t) n))
            return juce::Result::fail ("The disk is full.");
        done += (std::uint64_t) std::max (n, 0);
        progress = (double) done / (double) i.recipe.bytes;
        if (threadShouldExit())
            return juce::Result::fail ("Stopped.");
    }
    out.flush();
    return done == i.recipe.bytes ? juce::Result::ok() : juce::Result::fail ("The file did not arrive as a whole. Try again.");
}

juce::Result LargeStore::work (Item& i)
{
    tired.clear();
    const auto home = folder();
    if (const auto r = home.createDirectory(); r.failed())
        return r;
    if (! library().existsAsFile())
        return juce::Result::fail ("onnxruntime.dll is missing beside the plug-in: install ZYGOTE VOICE again.");
    std::vector<const large::Recipe*> parts { &i.recipe };
    std::uint64_t whole = i.recipe.size;
    for (const auto& r : i.more)
    {
        parts.push_back (&r);
        whole += r.size;
    }
    const auto need = (juce::int64) (whole + (given == juce::File() ? i.recipe.bytes : 0) + (100u << 20));
    if (home.getBytesFreeOnVolume() < need)
        return juce::Result::fail ("The disk needs " + juce::String (need / 1000000) + " MB of free space for this.");
    const juce::TemporaryFile temporary (home.getChildFile (juce::String (i.recipe.file)));
    auto official = given;
    if (official == juce::File())
    {
        official = temporary.getFile();
        if (const auto r = load (i, official); r.failed())
            return r;
    }
    if (i.recipe.name == large::kSpeechCleaner)
        return unpack (i, official);
    if (const auto r = homeOf (home, i).createDirectory(); r.failed())
        return r;
    for (std::size_t k = 0; k < parts.size(); ++k)
        if (const auto r = workOn (*parts[k], k == 0 ? homeOf (home, i) : home, k == 0 ? i.part : juce::String (parts[k]->name), official, (double) k / (double) parts.size(), 1.0 / (double) parts.size()); r.failed())
            return r;
    return i.recipe.name == large::scribe::kNets[0] ? tryScribe() : i.recipe.name == "live" ? tryLive() : juce::Result::ok();
}

/** The whole live engine on a voice made of formulas, on the device that will be used, once for another voice and once for a mended one. */
juce::Result LargeStore::tryLive()
{
    if (! canWorkLive (false) || ! canWorkLive (true) || setup().card < 0)
        return juce::Result::ok(); // the networks that it shares with the engine for files are still missing; or there is no card, and a processor is too slow for it anyway
    step = 2;
    const auto check = resource ("live.check");
    std::vector<float> wanted (check.getSize() / sizeof (float)), all;
    std::memcpy (wanted.data(), check.getData(), wanted.size() * sizeof (float));
    std::string error;
    for (const bool mends : { false, true })
    {
        std::vector<float> rows;
        if (threadShouldExit())
            return juce::Result::fail ("Stopped.");
        if (! large::NaturalMoments::prove (setup(), mends, rows, error))
        {
            tired = "Installed, but it does not work here: " + juce::String (error);
            return juce::Result::ok();
        }
        all.insert (all.end(), rows.begin(), rows.end());
    }
    if (const double far = large::NaturalMoments::apart (all, wanted); far > 4.0)
        tired = "Installed, but here it does not say what it said in the laboratory (" + juce::String (juce::jmin (far, 99.0), 1) + " dB). Another driver of the graphics card may help.";
    return juce::Result::ok();
}

/** His three graphs only make sense together: they are tried on a vowel made of formulas, on the device that will be used. */
juce::Result LargeStore::tryScribe()
{
    const auto table = resource (large::scribe::kTable), check = resource (juce::String (large::scribe::kNets[2]) + ".check");
    if (table.isEmpty() || ! folder().getChildFile (large::scribe::kTable).replaceWithData (table.getData(), table.getSize()))
        return juce::Result::fail ("Nothing can be written to " + folder().getFullPathName());
    step = 2;
    std::vector<float> wanted (check.getSize() / sizeof (float));
    std::memcpy (wanted.data(), check.getData(), wanted.size() * sizeof (float));
    large::LargeNets nets (setup());
    std::string error;
    double worst = 0.0;
    if (large::scribe::check (nets, wanted, worst, error) && worst < 0.5)
        return juce::Result::ok();
    if (setup().card < 0)
        return juce::Result::fail (error.empty() ? juce::String ("The network does not say here what it said in the laboratory.") : juce::String (error));
    tired = "Installed, but the graphics card cannot run it" + (error.empty() ? juce::String (".") : " (" + juce::String (error) + ").") + " Choose the processor below, which takes longer, or go without the words.";
    return juce::Result::ok();
}

/** The fingerprint first; then three files of the archive, and nothing else of it. */
juce::Result LargeStore::unpack (const Item& i, const juce::File& official)
{
    step = 1;
    juce::MemoryBlock packed;
    if (official.getSize() != (juce::int64) i.recipe.bytes || ! official.loadFileAsData (packed))
        return juce::Result::fail ("This is not the official file " + juce::String (i.recipe.file) + ".");
    large::Sha256 print;
    print.add (packed.getData(), packed.getSize());
    if (print.finish() != i.recipe.sha256)
        return juce::Result::fail ("This is not the official file " + juce::String (i.recipe.file) + ": its fingerprint is another one.");
    juce::MemoryBlock tar;
    juce::GZIPDecompressorInputStream (new juce::MemoryInputStream (packed, false), true, juce::GZIPDecompressorInputStream::gzipFormat).readIntoMemoryBlock (tar, 256 << 20);
    const auto home = folder().getChildFile (large::kSpeechCleaner);
    if (const auto r = home.createDirectory(); r.failed())
        return r;
    const auto* data = static_cast<const char*> (tar.getData());
    int laid = 0;
    for (std::size_t place = 0; place + 512 <= tar.getSize() && data[place] != 0;) // a header of 512 bytes for every file: its name, at 124 its size in octal digits
    {
        const std::string whole (data + place, data + place + strnlen (data + place, 100)), name = whole.substr (whole.find_last_of ('/') + 1);
        std::uint64_t size = 0;
        for (int k = 0; k < 11; ++k)
            if (const char c = data[place + 124 + (std::size_t) k]; c >= '0' && c <= '7')
                size = 8 * size + (std::uint64_t) (c - '0');
        place += 512;
        if (size > tar.getSize() - place)
            break;
        for (const char* f : kSpeechGraphs)
            if (name == f)
                laid += home.getChildFile (f).replaceWithData (data + place, (std::size_t) size) ? 1 : 0;
        place += (std::size_t) ((size + 511) / 512 * 512);
    }
    return laid == (int) std::size (kSpeechGraphs) ? juce::Result::ok() : juce::Result::fail ("The archive could not be unpacked to " + home.getFullPathName());
}

juce::Result LargeStore::workOn (const large::Recipe& recipe, const juce::File& home, const juce::String& part, const juce::File& official, double from, double share)
{
    step = 1;
    progress = from;
    std::string error;
    const auto name = juce::String (recipe.name);
    const auto weights = home.getChildFile (name + ".weights");
    if (! large::install (recipe, pathOf (official), pathOf (weights), [this, from, share] (double p) { progress = from + share * p; return ! threadShouldExit(); }, error))
        return juce::Result::fail (error);
    for (const char* e : { ".onnx", ".txt", ".check", ".card.onnx" })
    {
        const bool his = juce::String (e) == ".txt" || juce::String (e) == ".check"; // the graph is that of the one he stands in for
        const auto data = resource ((his ? part : name) + e);
        if (data.isEmpty() && juce::String (e) == ".card.onnx")
            (void) home.getChildFile (name + e).deleteFile(); // not every network has one
        else if (data.isEmpty() || ! home.getChildFile (name + e).replaceWithData (data.getData(), data.getSize()))
            return juce::Result::fail ("Nothing can be written to " + home.getFullPathName());
    }
    for (const auto& f : graphsBeside (name))
        if (const auto data = resource (f); ! home.getChildFile (f).replaceWithData (data.getData(), data.getSize()))
            return juce::Result::fail ("Nothing can be written to " + home.getFullPathName());
    if (recipe.output.empty())
        return juce::Result::ok(); // tried out together with others (tryScribe, tryLive)
    // The answers of the laboratory have to come out here too, on the processor and on the card that will be used.
    step = 2;
    const auto check = resource (part + ".check");
    std::vector<float> numbers (check.getSize() / sizeof (float));
    std::memcpy (numbers.data(), check.getData(), numbers.size() * sizeof (float));
    const auto runtime = large::Runtime::open (pathOf (library()), error);
    if (runtime == nullptr)
        return juce::Result::fail (error);
    const auto place = setup();
    std::vector<int> devices { -1 };
    if (place.card >= 0)
        devices.push_back (place.card);
    for (const int device : devices)
    {
        large::Runtime::Options o;
        o.card = device;
        o.threads = place.threads;
        const auto card = home.getChildFile (name + ".card.onnx");
        const auto net = runtime->network (pathOf (device >= 0 && card.existsAsFile() ? card : home.getChildFile (name + ".onnx")), o, error);
        large::Distance far;
        const bool good = net != nullptr && large::check (*net, recipe, numbers, far, error) && (device < 0 ? far.same() : far.close());
        if (! good && device < 0)
        {
            (void) weights.deleteFile();
            return juce::Result::fail (error.empty() ? juce::String ("The network does not say here what it said in the laboratory.") : juce::String (error));
        }
        if (! good)
        {
            settings->setValue ("card", -1); // the rest is laid down for the processor
            tired = "Installed, but the graphics card could not run " + name + " (" + (error.empty() ? "its numbers are " + juce::String (juce::jmin (999.0, 100.0 * far.share), 0) + " % off" : juce::String (error))
                    + "): the processor does the work now. Choose the card again below when no other program uses it.";
        }
    }
    return juce::Result::ok();
}
} // namespace zygote::networks
