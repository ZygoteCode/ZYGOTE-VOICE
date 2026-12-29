#pragma once

#include "Large/LargeEngine.h"
#include "Large/Rvc.h"

#include <juce_data_structures/juce_data_structures.h>

namespace zygote::networks
{
/** The big networks of others that the engine for files uses. The plug-in brings their graphs and a table of which number belongs where, never
    their weights: those come from the official pages, on the user's click, are checked by their fingerprint, laid down and tried out.
    One for all instances. */
class LargeStore final : private juce::Thread, public juce::ChangeBroadcaster
{
public:
    LargeStore();
    ~LargeStore() override;

    struct Item
    {
        large::Recipe recipe;
        std::vector<large::Recipe> more; // further networks that lie in the same file
        juce::String title, purpose;
        std::array<int, 4> role {}; // for every engine: 0 not used, 1 makes it better, 2 does not work without it
        bool mayDownload = false; // its licence is stated. Otherwise we only say where it is
        bool installed = false;
        juce::String problem;     // of the last attempt
    };
    [[nodiscard]] const std::vector<Item>& items() const noexcept { return list; }
    /** How files are converted. Light: the engine of the plug-in alone. Large: every sound made anew by BigVGAN. Rvc: a voice that somebody has
        trained with RVC v2 or Applio. Natural: the voice itself says or sings it, copied from its recordings (Large/Natural.h). */
    enum Engine
    {
        Light = 0,
        Large,
        Rvc,
        Natural
    };
    /** Everything that the chosen engine needs is installed, and ONNX Runtime lies beside the plug-in. */
    [[nodiscard]] bool ready() const;
    /** Whisper large is installed: it can write down what is said in a recording. */
    [[nodiscard]] bool canWrite() const;
    /** What the live engine works with is installed: to change a voice, or to mend one. */
    [[nodiscard]] bool canWorkLive (bool mends) const;
    /** The language of the recordings, "it", ..; empty: whatever they sound like. */
    [[nodiscard]] juce::String language() const { return settings->getValue ("language"); }
    void setLanguage (const juce::String& l) { settings->setValue ("language", l); }

    /** Loads the official file, lays its numbers down and deletes it again. Whoever calls has shown what is loaded, from where, how much and under
        which licence, and somebody has said yes. */
    bool download (int item);
    /** Everything that this engine works with and that is still missing, one after the other. The same holds for whoever calls, for all of it at once. A failure or cancel() ends it. */
    bool downloadAll (Engine e);
    /** What that would be. */
    [[nodiscard]] std::vector<int> missing (Engine e) const;
    /** The same with an official file that somebody has loaded himself; it stays where it is. */
    bool install (int item, const juce::File& official);
    void remove (int item);
    void cancel() { signalThreadShouldExit(); }
    [[nodiscard]] int working() const noexcept { return isThreadRunning() ? at.load() : -1; }
    [[nodiscard]] double getProgress() const noexcept { return progress.load(); }
    [[nodiscard]] juce::String activity() const;

    // ---- voices of RVC v2 and Applio ----
    struct Voice
    {
        juce::String name;
        juce::File folder;
        large::RvcKind kind;
        [[nodiscard]] juce::File index() const { return folder.getChildFile ("voice.index"); }
    };
    [[nodiscard]] const std::vector<Voice>& voices() const noexcept { return known; }
    /** Lays the numbers of a .pth down for our graph. Whoever calls has asked whether the voice may be used, and somebody has said yes. */
    bool addVoice (const juce::File& pth);
    juce::Result addIndex (int voice, const juce::File& index);
    void removeVoice (int voice);
    /** The voice that files are converted to; null: none. */
    [[nodiscard]] const Voice* chosen() const;
    void choose (int voice);
    [[nodiscard]] bool addingVoice() const noexcept { return isThreadRunning() && at.load() == kVoice; }
    [[nodiscard]] const juce::String& voiceProblem() const noexcept { return trouble; }

    // ---- what the user has chosen for files ----
    [[nodiscard]] Engine engine() const { return (Engine) juce::jlimit (0, 3, settings->getIntValue ("engine", (int) Natural)); }
    void setEngine (Engine e) { settings->setValue ("engine", (int) e); }
    /** Graphics card or processor (-1). */
    [[nodiscard]] const std::vector<large::Card>& cards() const noexcept { return found; }
    [[nodiscard]] int card() const;
    void setCard (int index);
    /** Seconds of work for a second of sound with the chosen engine, from the last file on the same device; 0: not known yet. */
    [[nodiscard]] double costOf (int cardIndex) const { return settings->getDoubleValue ("cost" + juce::String ((int) engine()) + "_" + juce::String (cardIndex), 0.0); }
    void remember (int cardIndex, double cost) { settings->setValue ("cost" + juce::String ((int) engine()) + "_" + juce::String (cardIndex), cost); }

    /** Seconds that the live engine may work on a chunk of so many rows on this device, as it has found out; 0: not known yet. */
    [[nodiscard]] double allowanceOf (int cardIndex, int chunk) const { return settings->getDoubleValue ("live" + juce::String (chunk) + "_" + juce::String (cardIndex), 0.0); }
    void rememberAllowance (int cardIndex, int chunk, double seconds) { settings->setValue ("live" + juce::String (chunk) + "_" + juce::String (cardIndex), seconds); }

    [[nodiscard]] large::LargeNets::Setup setup() const;
    [[nodiscard]] static juce::File folder();
    [[nodiscard]] static juce::File library();
    /** What lies in the folder under this name comes from the very file that this build knows, and its numbers lie where this build looks for them. The networks of an older version have the same names and the same
        size, and are none of ours any more. */
    [[nodiscard]] static bool isFromThatFile (const large::Recipe& r);
    /** Tests only. */
    static void setPlaces (const juce::File& folder, const juce::File& library);
    [[nodiscard]] static juce::MemoryBlock partOfThePlugin (const juce::String& file); // a graph, a table or a check

private:
    static constexpr int kVoice = 1000; // in place of an item
    void run() override;
    bool begin (int item, const juce::File& official);
    [[nodiscard]] juce::Result work (Item& item);
    [[nodiscard]] juce::Result workOn (const large::Recipe& recipe, const juce::File& official, double from, double share);
    [[nodiscard]] juce::Result tryScribe();
    [[nodiscard]] juce::Result tryLive();
    [[nodiscard]] juce::Result workVoice();
    [[nodiscard]] juce::Result load (const Item& item, const juce::File& to);
    void look();
    void renewGraphs();

    std::vector<Item> list;
    std::vector<Voice> known;
    juce::String trouble;
    juce::String tired; // what the graphics card could not do with the item at hand: everything is laid down all the same, and this is said at its end
    std::vector<large::Card> found;
    std::unique_ptr<juce::PropertiesFile> settings;
    std::atomic<int> at { -1 }, step { 0 };
    std::atomic<double> progress { 0.0 };
    juce::File given;
    std::vector<int> queue; // what comes after the item at hand; of the thread while it runs
};
} // namespace zygote::networks
