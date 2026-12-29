#include "Voices/VoiceLibrary.h"

#include "Voices/NaturalVoices.h"

namespace zygote::voices
{
namespace
{
juce::File& overridden()
{
    static juce::File f;
    return f;
}
} // namespace

juce::File VoiceLibrary::folder()
{
    return overridden() != juce::File() ? overridden() : juce::File::getSpecialLocation (juce::File::userDocumentsDirectory).getChildFile ("ZYGOTE VOICE").getChildFile ("Voices");
}

void VoiceLibrary::setFolderOverride (const juce::File& f) { overridden() = f; }

juce::File VoiceLibrary::fileFor (const juce::String& name)
{
    const auto clean = juce::File::createLegalFileName (name.trim());
    return folder().getChildFile (clean.isEmpty() ? "Voice" : clean).withFileExtension (VoiceFile::kExtension).getNonexistentSibling (true);
}

void VoiceLibrary::refresh()
{
    list.clear();
    wrong.clear();
    for (const auto& f : folder().findChildFiles (juce::File::findFiles, true, juce::String ("*") + VoiceFile::kExtension))
    {
        Entry e;
        e.file = f;
        if (const auto r = VoiceFile::read (f, e.header, true); r.failed())
            wrong.add (r.getErrorMessage());
        else if (find (e.header.id) == nullptr)
            list.push_back (std::move (e));
    }
    std::sort (list.begin(), list.end(), [] (const Entry& a, const Entry& b) { return a.header.name.compareNatural (b.header.name) < 0; });
}

const VoiceLibrary::Entry* VoiceLibrary::find (const juce::String& id) const
{
    for (const auto& e : list)
        if (e.header.id == id && id.isNotEmpty())
            return &e;
    return nullptr;
}

juce::Result VoiceLibrary::import (const juce::File& file)
{
    VoiceFile v;
    if (const auto r = VoiceFile::read (file, v); r.failed())
        return r;
    if (find (v.id) != nullptr)
        return juce::Result::fail (v.name + " is already in the library.");
    (void) folder().createDirectory();
    if (! file.copyFileTo (fileFor (v.name)))
        return juce::Result::fail ("The voice could not be copied into the library.");
    refresh();
    return juce::Result::ok();
}

juce::Result VoiceLibrary::rename (const juce::String& id, const juce::String& name, const juce::StringArray& tags, const juce::String& notes)
{
    const auto* e = find (id);
    VoiceFile v;
    if (e == nullptr || name.trim().isEmpty())
        return juce::Result::fail ("A voice needs a name.");
    if (const auto r = VoiceFile::read (e->file, v); r.failed())
        return r;
    v.name = name.trim();
    v.tags = tags;
    v.notes = notes;
    const auto r = v.write (e->file);
    refresh();
    return r;
}

juce::Result VoiceLibrary::destroy (const juce::String& id)
{
    const auto* e = find (id);
    if (e == nullptr)
        return juce::Result::fail ("This voice is not in the library.");
    const auto f = e->file;
    const auto wipe = [] (const juce::File& file) {
        if (! file.existsAsFile())
            return true;
        const auto size = file.getSize();
        {
            juce::FileOutputStream o (file);
            if (o.openedOk())
            {
                o.setPosition (0);
                const juce::HeapBlock<char> zeros (65536, true);
                for (juce::int64 at = 0; at < size; at += 65536)
                    o.write (zeros, (std::size_t) std::min<juce::int64> (65536, size - at));
                o.flush();
            }
        }
        return file.deleteFile();
    };
    const bool heard = wipe (f.withFileExtension (kHeard)); // what the natural engine has kept of it
    const bool gone = wipe (f) && heard;
    refresh();
    return gone ? juce::Result::ok() : juce::Result::fail ("The voice could not be deleted: " + f.getFullPathName());
}

juce::Result VoiceLibrary::exportTo (const juce::String& id, const juce::File& target, bool withRecordings) const
{
    const auto* e = find (id);
    VoiceFile v;
    if (e == nullptr)
        return juce::Result::fail ("This voice is not in the library.");
    if (const auto r = VoiceFile::read (e->file, v); r.failed())
        return r;
    return v.write (target.withFileExtension (VoiceFile::kExtension), withRecordings);
}
} // namespace zygote::voices
