// zvoice_ui_snapshot - draws the editor off-screen after processing a WAV file, so the interface can be reviewed and documented
// without a host.
//
//   zvoice_ui_snapshot out.png [--in file.wav] [--size WxH] [--scale 1] [--view voices|restore|performance|spectrogram|chain|file|rvc|networks]
//                      [--models folder] [--voice "Name=reference.wav"]... [--form 1] [--large folder] [--card n] [--said "file.wav=word:0.9 .."] [--rvc voice.pth] [--files a.wav;b.wav] [--set key=value]...
//   --rvc: a voice of RVC, which is added to the folder of the networks. --form 1 with --view rvc: its settings for files. --files: what lies on the page FILE.
//   --large: the engine for files is the large one, with the networks of this folder. Voices are made in a temporary library; the first one becomes the target. --models: *.zvn files in place of those in the binary.

#include "PluginEditor/PluginEditor.h"
#include "PluginProcessor/PluginProcessor.h"
#include "RenderTool/WavFile.h"

namespace
{
juce::File models;
}

int main (int argc, char** argv)
{
    if (argc < 2)
    {
        std::printf ("usage: zvoice_ui_snapshot out.png [--in file.wav] [--size WxH] [--view name] [--models folder] [--voice name=file.wav]... [--form 1] [--set key=value]...\n");
        return 2;
    }
    using namespace zygote;
    const auto here = juce::File::getCurrentWorkingDirectory();
    const auto out = here.getChildFile (juce::String::fromUTF8 (argv[1]));
    const juce::ScopedJuceInitialiser_GUI gui;
    const auto scratch = juce::File::getSpecialLocation (juce::File::tempDirectory).getChildFile ("zygote_voice_snapshot_" + juce::String::toHexString (juce::Random::getSystemRandom().nextInt()));
    voices::VoiceLibrary::setFolderOverride (scratch.getChildFile ("Voices"));
    presets::PresetManager::setRootDirectoryOverride (scratch.getChildFile ("Presets"));
    networks::LargeStore::setPlaces (scratch.getChildFile ("Networks"), juce::File (ZYGOTE_ORT_LIBRARY));
    juce::String view ("voices"), in, size ("1300x840");
    juce::String said, rvc, files;
    int large = 0, card = -2;
    float scale = 1.0f; // points of the picture for one of the page
    bool form = false;
    juce::StringArray make;
    std::vector<std::pair<juce::String, float>> settings;
    for (int i = 2; i + 1 < argc; i += 2)
    {
        const juce::String key (argv[i]), value (juce::String::fromUTF8 (argv[i + 1]));
        if (key == "--in") in = value;
        else if (key == "--size") size = value;
        else if (key == "--scale") scale = juce::jlimit (0.25f, 4.0f, value.getFloatValue());
        else if (key == "--view") view = value;
        else if (key == "--form") form = value.getIntValue() != 0;
        else if (key == "--large")
        {
            large = juce::jmax (large, 1);
            networks::LargeStore::setPlaces (here.getChildFile (value), juce::File (ZYGOTE_ORT_LIBRARY));
        }
        else if (key == "--engine") large = value.getIntValue();
        else if (key == "--card") card = value.getIntValue(); // -1: the processor
        else if (key == "--said") said = value; // recording.wav=word:0.9 word:0.3 ..: what is said in the file, and how sure the scribe is of every word
        else if (key == "--rvc") rvc = value;
        else if (key == "--files") files = value;
        else if (key == "--models") models = here.getChildFile (value);
        else if (key == "--voice") make.add (value);
        else if (key == "--set") settings.emplace_back (value.upToFirstOccurrenceOf ("=", false, false), value.fromFirstOccurrenceOf ("=", false, false).getFloatValue());
    }
    if (models != juce::File())
        networks::NetworkStore::sourceOverride() = [] {
            std::vector<std::pair<juce::String, juce::MemoryBlock>> files;
            for (const auto& f : models.findChildFiles (juce::File::findFiles, false, "*.zvn"))
            {
                juce::MemoryBlock b;
                if (f.loadFileAsData (b))
                    files.emplace_back (f.getFileName(), std::move (b));
            }
            return files;
        };
    int result = 0;
    {
        ZygoteVoiceProcessor processor;
        processor.getLargeStore().setEngine ((networks::LargeStore::Engine) large);
        if (card > -2)
            processor.getLargeStore().setCard (card);
        processor.setNonRealtime (true); // the natural engine is waited for
        if (rvc.isNotEmpty())
        {
            auto& s = processor.getLargeStore();
            if (s.addVoice (here.getChildFile (rvc)))
                while (s.working() >= 0)
                    juce::Thread::sleep (20);
            if (s.voiceProblem().isNotEmpty())
                std::fprintf (stderr, "%s\n", s.voiceProblem().toRawUTF8());
            processor.chooseRvcVoice (s.lastVoice());
        }
        if (said.isNotEmpty())
        {
            auto& t = processor.getSpokenText();
            t.follow (here.getChildFile (said.upToFirstOccurrenceOf ("=", false, false)));
            for (const auto& w : juce::StringArray::fromTokens (said.fromFirstOccurrenceOf ("=", false, false), " ", {}))
            {
                const double at = 0.4 * (double) t.script.words.size();
                t.script.words.push_back ({ w.upToLastOccurrenceOf (":", false, false).toStdString(), at, at + 0.4, w.fromLastOccurrenceOf (":", false, false).getFloatValue() });
            }
            t.text = juce::String::fromUTF8 (t.script.text().c_str());
        }
        for (const auto& [id, value] : settings)
            if (auto* p = processor.getValueTreeState().getParameter (id))
                p->setValueNotifyingHost (p->convertTo0to1 (value));
            else
            {
                std::fprintf (stderr, "unknown parameter %s\n", id.toRawUTF8());
                return 2;
            }
        for (const auto& m : make)
        {
            voices::VoiceMaker::Order o;
            o.files = { here.getChildFile (m.fromFirstOccurrenceOf ("=", false, false)) };
            o.voice.name = m.upToFirstOccurrenceOf ("=", false, false);
            o.voice.consent.confirmed = true;
            o.voice.consent.date = juce::Time::getCurrentTime().toISO8601 (true);
            o.target = voices::VoiceLibrary::fileFor (o.voice.name);
            const auto r = voices::VoiceMaker::make (o, processor.getNetworks(), [] (double, const juce::String&) { return true; });
            if (r.failed())
                std::fprintf (stderr, "%s: %s\n", o.voice.name.toRawUTF8(), r.getErrorMessage().toRawUTF8());
        }
        processor.getLibrary().refresh();
        if (! processor.getLibrary().voices().empty())
            for (const auto& e : processor.getLibrary().voices())
                if (e.header.name == make[0].upToFirstOccurrenceOf ("=", false, false))
                {
                    const auto id = e.header.id;
                    processor.chooseVoice (voice::VoiceEngine::TargetA, id);
                    break;
                }

        tools::AudioData audio;
        std::string error;
        if (in.isNotEmpty() && ! tools::readWav (in.toStdString(), audio, error))
        {
            std::fprintf (stderr, "error: %s\n", error.c_str());
            return 1;
        }
        const double fs = in.isNotEmpty() ? audio.sampleRate : 48000.0;
        constexpr int block = 512;
        processor.setPlayConfigDetails (2, 2, fs, block);
        processor.prepareToPlay (fs, block);
        const std::unique_ptr<juce::AudioProcessorEditor> base (processor.createEditorAndMakeActive());
        auto* editor = dynamic_cast<ZygoteVoiceEditor*> (base.get());
        if (editor == nullptr)
            return 1;
        editor->setSize (size.upToFirstOccurrenceOf ("x", false, true).getIntValue(), size.fromFirstOccurrenceOf ("x", false, true).getIntValue());
        const char* views[] = { "voices", "restore", "performance", "spectrogram", "chain", "file", "rvc", "networks" };
        for (int i = 0; i < (int) ZygoteVoiceEditor::View::Count; ++i)
            if (view == views[i])
                editor->showView ((ZygoteVoiceEditor::View) i);
        if (form && view == "rvc")
            editor->getRvc().showSettings (true);
        else if (form)
            editor->getBrowser().openForm (true);
        if (files.isNotEmpty())
        {
            juce::StringArray all;
            for (const auto& f : juce::StringArray::fromTokens (files, ";", {}))
                all.add (here.getChildFile (f).getFullPathName());
            editor->getFiles().filesDropped (all, 0, 0);
        }

        juce::AudioBuffer<float> buffer (2, block);
        juce::MidiBuffer midi;
        const int total = in.isNotEmpty() ? audio.numSamples() : (int) (2.0 * fs);
        for (int at = 0; at + block <= total; at += block)
        {
            buffer.clear();
            if (in.isNotEmpty())
                for (int ch = 0; ch < 2; ++ch)
                    buffer.copyFrom (ch, 0, audio.channels[(std::size_t) juce::jmin (ch, audio.numChannels() - 1)].data() + at, block);
            processor.processBlock (buffer, midi);
            if ((at / block) % 3 == 0)
                editor->refreshFromProcessor();
        }
        for (int k = 0; k < 12; ++k)
            editor->refreshFromProcessor();
        const auto image = editor->createComponentSnapshot (editor->getLocalBounds(), true, scale);
        (void) out.deleteFile();
        juce::FileOutputStream stream (out);
        if (! stream.openedOk() || ! juce::PNGImageFormat().writeImageToStream (image, stream))
            result = 1;
        else
            std::printf ("wrote %s\n", out.getFullPathName().toRawUTF8());
    }
    (void) scratch.deleteRecursively();
    return result;
}
