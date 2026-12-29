#include "Networks/LargeStore.h"

#include "Large/Scribe.h"
#include "Large/NaturalLive.h"

#include <ZygoteVoiceLarge.h>

namespace zygote::networks
{
namespace
{
struct Places
{
    juce::File folder, library;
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
} // namespace

juce::File LargeStore::folder()
{
    return places().folder != juce::File() ? places().folder : juce::File::getSpecialLocation (juce::File::userDocumentsDirectory).getChildFile ("ZYGOTE VOICE").getChildFile ("Networks");
}
juce::File LargeStore::library() { return places().library != juce::File() ? places().library : juce::File::getSpecialLocation (juce::File::currentExecutableFile).getSiblingFile ("onnxruntime.dll"); }
void LargeStore::setPlaces (const juce::File& f, const juce::File& l) { places() = { f, l }; }
bool LargeStore::isFromThatFile (const large::Recipe& r)
{
    const auto table = large::Recipe::read (r.name, folder().getChildFile (juce::String (r.name) + ".txt").loadFileAsString().toStdString());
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
                                 { "contentvec", "ContentVec", "Hears what is said, the way voices of RVC v2 and Applio have learnt to.", 0, 2, 0, {} } };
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
            i.title = k.title;
            i.purpose = k.purpose;
            i.role = { 0, k.large, k.rvc, k.natural };
            list.push_back (std::move (i));
        }
    juce::PropertiesFile::Options o;
    o.applicationName = "settings";
    o.filenameSuffix = ".xml";
    o.millisecondsBeforeSaving = 500;
    settings = std::make_unique<juce::PropertiesFile> (folder().getChildFile ("settings.xml"), o);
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
    const auto renew = [&] (const large::Recipe& r) {
        const auto name = juce::String (r.name);
        if ((std::uint64_t) folder().getChildFile (name + ".weights").getSize() != r.size || ! isFromThatFile (r))
            return;
        auto files = graphsBeside (name);
        files.addArray ({ name + ".onnx", name + ".card.onnx", name + ".check" });
        for (const auto& f : files)
            if (const auto data = resource (f); ! data.isEmpty())
            {
                const auto there = folder().getChildFile (f);
                juce::MemoryBlock old;
                if ((std::size_t) there.getSize() != data.getSize() || (closely && ! (there.loadFileAsData (old) && old == data)))
                    good = there.replaceWithData (data.getData(), data.getSize()) && good;
            }
    };
    for (const auto& i : list)
    {
        renew (i.recipe);
        std::for_each (i.more.begin(), i.more.end(), renew);
    }
    if (closely && good && folder().isDirectory())
        settings->setValue ("graphs", mine);
}

void LargeStore::look()
{
    renewGraphs();
    const large::LargeNets nets (setup());
    const auto there = [&nets] (const large::Recipe& r) { return nets.has (r.name.c_str()) && (std::uint64_t) folder().getChildFile (juce::String (r.name) + ".weights").getSize() == r.size && isFromThatFile (r); };
    for (auto& i : list)
        i.installed = there (i.recipe) && std::all_of (i.more.begin(), i.more.end(), there);
    known.clear();
    for (const auto& f : folder().getChildFile ("RVC").findChildFiles (juce::File::findDirectories, false))
        if (const auto info = juce::JSON::parse (f.getChildFile ("voice.json")); info["confirmed"].operator bool())
            for (const char* g : large::RvcKind::kGraphs)
                if (info["graph"].toString() == g && f.getChildFile (juce::String (g) + ".weights").existsAsFile() && f.getChildFile (juce::String (g) + ".onnx").existsAsFile())
                    known.push_back ({ info["name"].toString(), f, { g, (int) info["rate"] } });
    std::sort (known.begin(), known.end(), [] (const Voice& a, const Voice& b) { return a.name.compareIgnoreCase (b.name) < 0; });
}

bool LargeStore::ready() const
{
    const auto e = engine();
    return e == Light || (library().existsAsFile() && ! list.empty() && std::all_of (list.begin(), list.end(), [e] (const Item& i) { return i.installed || i.role[(std::size_t) e] < 2; }) && (e != Rvc || chosen() != nullptr));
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
    if (isThreadRunning() || item < 0 || (item >= (int) list.size() && item != kVoice))
        return false;
    given = official;
    at = item;
    step = 0;
    progress = 0.0;
    if (item == kVoice)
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
        if (list[i].role[(std::size_t) e] > 0 && ! list[i].installed && list[i].mayDownload)
            out.push_back ((int) i);
    // What does not work without comes first.
    std::stable_sort (out.begin(), out.end(), [this, e] (int a, int b) { return list[(std::size_t) a].role[(std::size_t) e] > list[(std::size_t) b].role[(std::size_t) e]; });
    return out;
}
bool LargeStore::downloadAll (Engine e)
{
    auto all = missing (e);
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
    const auto drop = [] (const large::Recipe& r) {
        for (const char* e : { ".weights", ".onnx", ".txt", ".check", ".card.onnx" })
            (void) folder().getChildFile (juce::String (r.name) + e).deleteFile();
        for (const auto& f : graphsBeside (r.name))
            (void) folder().getChildFile (f).deleteFile();
    };
    drop (list[(std::size_t) item].recipe);
    if (list[(std::size_t) item].recipe.name == large::scribe::kNets[0])
        (void) folder().getChildFile (large::scribe::kTable).deleteFile();
    for (const auto& r : list[(std::size_t) item].more)
        drop (r);
    look();
    sendChangeMessage();
}

bool LargeStore::addVoice (const juce::File& pth) { return pth.existsAsFile() && begin (kVoice, pth); }

juce::Result LargeStore::addIndex (int v, const juce::File& file)
{
    if (v < 0 || v >= (int) known.size())
        return juce::Result::fail ("Choose a voice first.");
    std::string error;
    if (large::RvcIndex::read (pathOf (file), error) == nullptr)
        return juce::Result::fail (error);
    const auto done = file.copyFileTo (known[(std::size_t) v].index()) ? juce::Result::ok() : juce::Result::fail ("The index could not be copied.");
    sendChangeMessage();
    return done;
}

void LargeStore::removeVoice (int v)
{
    if (isThreadRunning() || v < 0 || v >= (int) known.size())
        return;
    const auto& f = known[(std::size_t) v].folder;
    for (const char* g : large::RvcKind::kGraphs)
        for (const char* e : { ".onnx", ".weights" })
            (void) f.getChildFile (juce::String (g) + e).deleteFile();
    (void) f.getChildFile ("voice.json").deleteFile();
    (void) f.getChildFile ("voice.index").deleteFile();
    if (f.getNumberOfChildFiles (juce::File::findFilesAndDirectories) == 0)
        (void) f.deleteFile();
    look();
    sendChangeMessage();
}

const LargeStore::Voice* LargeStore::chosen() const
{
    const auto name = settings->getValue ("rvc");
    for (const auto& v : known)
        if (v.folder.getFileName() == name)
            return &v;
    return known.empty() ? nullptr : &known.front();
}
void LargeStore::choose (int v)
{
    if (v >= 0 && v < (int) known.size())
        settings->setValue ("rvc", known[(std::size_t) v].folder.getFileName());
}

juce::Result LargeStore::workVoice()
{
    std::string error;
    const auto kind = large::RvcKind::of (pathOf (given), error);
    if (! kind)
        return juce::Result::fail (error);
    const auto name = given.getFileNameWithoutExtension();
    const auto recipe = large::Recipe::read (kind->graph, resource (juce::String (kind->graph) + ".txt").toString().toStdString());
    const auto graph = resource (juce::String (kind->graph) + ".onnx");
    const auto home = folder().getChildFile ("RVC").getChildFile (juce::File::createLegalFileName (name));
    if (const auto r = home.createDirectory(); r.failed())
        return r;
    if (! recipe || graph.isEmpty())
        return juce::Result::fail ("This build lacks the graph for such voices.");
    if (home.getBytesFreeOnVolume() < (juce::int64) recipe->size + (100 << 20))
        return juce::Result::fail ("The disk needs " + juce::String (((juce::int64) recipe->size + (100 << 20)) / 1000000) + " MB of free space for this.");
    step = 1;
    if (! large::layDown (*recipe, pathOf (given), pathOf (home.getChildFile (juce::String (kind->graph) + ".weights")), [this] (double p) { progress = p; return ! threadShouldExit(); }, error))
        return juce::Result::fail (error);
    auto* o = new juce::DynamicObject();
    o->setProperty ("name", name);
    o->setProperty ("graph", juce::String (kind->graph));
    o->setProperty ("rate", kind->rate);
    o->setProperty ("confirmed", true);
    o->setProperty ("date", juce::Time::getCurrentTime().toISO8601 (true));
    if (! home.getChildFile (juce::String (kind->graph) + ".onnx").replaceWithData (graph.getData(), graph.getSize()) || ! home.getChildFile ("voice.json").replaceWithText (juce::JSON::toString (juce::var (o))))
        return juce::Result::fail ("Nothing can be written to " + home.getFullPathName());
    settings->setValue ("rvc", home.getFileName());
    return juce::Result::ok();
}

void LargeStore::run()
{
    if (at.load() == kVoice)
    {
        const auto r = workVoice();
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
    for (std::size_t k = 0; k < parts.size(); ++k)
        if (const auto r = workOn (*parts[k], official, (double) k / (double) parts.size(), 1.0 / (double) parts.size()); r.failed())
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

juce::Result LargeStore::workOn (const large::Recipe& recipe, const juce::File& official, double from, double share)
{
    const auto home = folder();
    step = 1;
    progress = from;
    std::string error;
    const auto name = juce::String (recipe.name);
    const auto weights = home.getChildFile (name + ".weights");
    if (! large::install (recipe, pathOf (official), pathOf (weights), [this, from, share] (double p) { progress = from + share * p; return ! threadShouldExit(); }, error))
        return juce::Result::fail (error);
    for (const char* e : { ".onnx", ".txt", ".check", ".card.onnx" })
    {
        const auto data = resource (name + e);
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
    const auto check = resource (name + ".check");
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
