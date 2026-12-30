#include "Voices/SoundFile.h"

#include "Large/LiveStream.h"

#include <juce_core/juce_core.h>

#if JUCE_WINDOWS
 #include <mfapi.h>
 #include <mfidl.h>
 #include <mfreadwrite.h>
 #include <wrl/client.h>
#endif

namespace zygote::voices
{
namespace
{
juce::String told (const std::unordered_map<juce::String, juce::String>& says, const char* what)
{
    const auto it = says.find (what);
    return it != says.end() ? it->second : juce::String();
}

// ---- what a file says about itself, where the writer of its kind does not write it ----

void big (juce::MemoryBlock& b, std::uint32_t v, int bytes = 4)
{
    for (int k = bytes - 1; k >= 0; --k)
        b.append (std::array { (char) (v >> (8 * k)) }.data(), 1);
}
void little (juce::MemoryBlock& b, std::uint32_t v)
{
    for (int k = 0; k < 4; ++k)
        b.append (std::array { (char) (v >> (8 * k)) }.data(), 1);
}
void text (juce::MemoryBlock& b, const juce::String& s) { b.append (s.toRawUTF8(), s.getNumBytesAsUTF8()); }

/** FLAC: the block of comments, in place of the empty one that every encoder leaves. */
bool commentFlac (const juce::File& f, const juce::String& comment)
{
    juce::MemoryBlock all;
    if (! f.loadFileAsData (all) || all.getSize() < 42 || std::memcmp (all.getData(), "fLaC", 4) != 0)
        return false;
    juce::MemoryBlock body, out;
    const juce::String vendor ("ZYGOTE VOICE"), line ("COMMENT=" + comment);
    little (body, (std::uint32_t) vendor.getNumBytesAsUTF8());
    text (body, vendor);
    little (body, 1);
    little (body, (std::uint32_t) line.getNumBytesAsUTF8());
    text (body, line);
    out.append ("fLaC", 4);
    const auto* d = static_cast<const std::uint8_t*> (all.getData());
    std::size_t at = 4;
    for (bool last = false, first = true; ! last; first = false)
    {
        if (at + 4 > all.getSize())
            return false;
        last = (d[at] & 0x80) != 0;
        const int kind = d[at] & 0x7f;
        const std::size_t size = (std::size_t) d[at + 1] << 16 | (std::size_t) d[at + 2] << 8 | d[at + 3];
        if (at + 4 + size > all.getSize())
            return false;
        if (kind != 4)
        {
            big (out, (std::uint32_t) kind, 1);
            out.append (d + at + 1, 3 + size);
        }
        if (first) // its numbers stay the first of all; ours come next
        {
            big (out, 4, 1);
            big (out, (std::uint32_t) body.getSize(), 3);
            out.append (body.getData(), body.getSize());
        }
        at += 4 + size;
    }
    // Whichever block is the last one now says so.
    auto* o = static_cast<std::uint8_t*> (out.getData());
    for (std::size_t p = 4;;)
    {
        const std::size_t next = p + 4 + ((std::size_t) o[p + 1] << 16 | (std::size_t) o[p + 2] << 8 | o[p + 3]);
        if (next >= out.getSize())
        {
            o[p] |= 0x80;
            break;
        }
        p = next;
    }
    out.append (d + at, all.getSize() - at);
    return f.replaceWithData (out.getData(), out.getSize());
}

/** MP3: an ID3 tag before the first sound. */
bool commentMp3 (const juce::File& f, const juce::String& comment, const juce::String& software)
{
    juce::MemoryBlock frames, out, all;
    const auto frame = [&frames] (const char* id, const juce::String& before, const juce::String& s) {
        frames.append (id, 4);
        big (frames, (std::uint32_t) (1 + before.getNumBytesAsUTF8() + s.getNumBytesAsUTF8()));
        big (frames, 0, 2);
        big (frames, 0, 1); // letters of one byte
        text (frames, before);
        text (frames, s);
    };
    // A language, and an empty name that ends with a zero.
    frames.append ("COMM", 4);
    big (frames, (std::uint32_t) (1 + 3 + 1 + comment.getNumBytesAsUTF8()));
    big (frames, 0, 2);
    big (frames, 0, 1);
    frames.append ("eng", 3);
    big (frames, 0, 1);
    text (frames, comment);
    frame ("TSSE", {}, software);
    if (! f.loadFileAsData (all))
        return false;
    out.append ("ID3", 3);
    big (out, 3, 1);
    big (out, 0, 2);
    const auto size = (std::uint32_t) frames.getSize();
    for (int k = 3; k >= 0; --k)
        big (out, (size >> (7 * k)) & 0x7f, 1);
    out.append (frames.getData(), frames.getSize());
    out.append (all.getData(), all.getSize());
    return f.replaceWithData (out.getData(), out.getSize());
}

/** M4A: the comment where iTunes looks for it, at the end of the box "moov", if that is the last one of the file, as Windows writes it. */
bool commentM4a (const juce::File& f, const juce::String& comment)
{
    juce::MemoryBlock all;
    if (! f.loadFileAsData (all))
        return false;
    auto* d = static_cast<std::uint8_t*> (all.getData());
    const auto number = [&d] (std::size_t p) { return (std::uint32_t) d[p] << 24 | (std::uint32_t) d[p + 1] << 16 | (std::uint32_t) d[p + 2] << 8 | d[p + 3]; };
    const auto box = [] (const char* id, const juce::MemoryBlock& inside) {
        juce::MemoryBlock b;
        big (b, (std::uint32_t) (8 + inside.getSize()));
        b.append (id, 4);
        b.append (inside.getData(), inside.getSize());
        return b;
    };
    for (std::size_t at = 0; at + 8 <= all.getSize();)
    {
        const std::size_t size = number (at);
        const bool wide = size == 1 && at + 16 <= all.getSize(); // a box of more than 4 GB
        const std::size_t whole = wide ? (std::size_t) number (at + 12) : size;
        if (std::memcmp (d + at + 4, "moov", 4) == 0 && ! wide && at + whole == all.getSize())
        {
            juce::MemoryBlock data, handler, meta;
            big (data, 1);
            big (data, 0);
            text (data, comment);
            big (handler, 0);
            big (handler, 0);
            handler.append ("mdirappl", 8);
            big (handler, 0);
            big (handler, 0);
            big (handler, 0, 1);
            big (meta, 0);
            const auto h = box ("hdlr", handler), l = box ("ilst", box ("\xa9" "cmt", box ("data", data)));
            meta.append (h.getData(), h.getSize());
            meta.append (l.getData(), l.getSize());
            const auto u = box ("udta", box ("meta", meta));
            const auto now = (std::uint32_t) (whole + u.getSize());
            for (int k = 0; k < 4; ++k)
                d[at + (std::size_t) k] = (std::uint8_t) (now >> (8 * (3 - k)));
            all.append (u.getData(), u.getSize());
            return f.replaceWithData (all.getData(), all.getSize());
        }
        if (whole < 8)
            break;
        at += whole;
    }
    return true; // another order of the boxes: it goes without
}

// ---- WAV, FLAC, OGG ----

class JuceWriter final : public SoundWriter
{
public:
    juce::File file;
    juce::String kind, comment;
    std::unique_ptr<juce::AudioFormatWriter> writer;
    bool write (const juce::AudioBuffer<float>& b, int n) override { return writer->writeFromAudioSampleBuffer (b, 0, n); }
    bool finish() override
    {
        writer.reset();
        return kind != "flac" || comment.isEmpty() || commentFlac (file, comment);
    }
};

#if JUCE_WINDOWS
// ---- MP3 and M4A with the encoders of Windows ----

using Microsoft::WRL::ComPtr;

/** Media Foundation, opened when somebody asks for it: a Windows without it (the editions "N") still opens the plug-in. */
struct Foundation
{
    Foundation()
    {
        if (plat.open ("mfplat.dll") && core.open ("mf.dll") && readWrite.open ("mfreadwrite.dll"))
        {
            start = (decltype (start)) plat.getFunction ("MFStartup");
            newType = (decltype (newType)) plat.getFunction ("MFCreateMediaType");
            newBuffer = (decltype (newBuffer)) plat.getFunction ("MFCreateMemoryBuffer");
            newSample = (decltype (newSample)) plat.getFunction ("MFCreateSample");
            typesOf = (decltype (typesOf)) core.getFunction ("MFTranscodeGetAudioOutputAvailableTypes");
            newWriter = (decltype (newWriter)) readWrite.getFunction ("MFCreateSinkWriterFromURL");
            there = start != nullptr && newType != nullptr && newBuffer != nullptr && newSample != nullptr && typesOf != nullptr && newWriter != nullptr && SUCCEEDED (start (MF_VERSION, MFSTARTUP_LITE));
        }
    }
    juce::DynamicLibrary plat, core, readWrite;
    HRESULT (WINAPI* start) (ULONG, DWORD) = nullptr;
    HRESULT (WINAPI* newType) (IMFMediaType**) = nullptr;
    HRESULT (WINAPI* newBuffer) (DWORD, IMFMediaBuffer**) = nullptr;
    HRESULT (WINAPI* newSample) (IMFSample**) = nullptr;
    HRESULT (WINAPI* typesOf) (REFGUID, DWORD, IMFAttributes*, IMFCollection**) = nullptr;
    HRESULT (WINAPI* newWriter) (LPCWSTR, IMFByteStream*, IMFAttributes*, IMFSinkWriter**) = nullptr;
    bool there = false;
};

class WindowsWriter final : public SoundWriter
{
public:
    WindowsWriter() : initialised (SUCCEEDED (CoInitializeEx (nullptr, COINIT_MULTITHREADED))) {}
    ~WindowsWriter() override
    {
        writer.Reset();
        if (initialised)
            CoUninitialize();
    }

    bool begin (const juce::File& f, const juce::String& k, double from, int count, const juce::String& c, const juce::String& s)
    {
        static const Foundation mf;
        if (! mf.there)
            return false;
        foundation = &mf;
        file = f;
        kind = k;
        comment = c;
        software = s;
        channels = count;
        // Both know 44.1 and 48 kHz; the nearest one that is not lower.
        rate = from <= 44100.0 ? 44100 : 48000;
        if (std::abs (from - rate) > 0.5)
            for (int i = 0; i < channels; ++i)
                other.emplace_back().prepare (from, rate);
        ComPtr<IMFMediaType> in, out;
        ComPtr<IMFCollection> all;
        if (FAILED (mf.typesOf (kind == "mp3" ? MFAudioFormat_MP3 : MFAudioFormat_AAC, MFT_ENUM_FLAG_ALL, nullptr, &all)))
            return false;
        DWORD n = 0;
        UINT32 best = 0;
        (void) all->GetElementCount (&n);
        for (DWORD i = 0; i < n; ++i)
        {
            ComPtr<IUnknown> one;
            ComPtr<IMFMediaType> type;
            if (FAILED (all->GetElement (i, &one)) || FAILED (one.As (&type)))
                continue;
            const auto number = [&type] (REFGUID key) { UINT32 v = 0; (void) type->GetUINT32 (key, &v); return v; };
            if (const auto bytes = number (MF_MT_AUDIO_AVG_BYTES_PER_SECOND); number (MF_MT_AUDIO_SAMPLES_PER_SECOND) == (UINT32) rate && number (MF_MT_AUDIO_NUM_CHANNELS) == (UINT32) channels && number (MF_MT_AAC_PAYLOAD_TYPE) == 0 && bytes > best)
            {
                best = bytes;
                out = type;
            }
        }
        if (out == nullptr || FAILED (mf.newType (&in)) || FAILED (mf.newWriter (file.getFullPathName().toWideCharPointer(), nullptr, nullptr, &writer)) || FAILED (writer->AddStream (out.Get(), &stream)))
            return false;
        const auto set = [&in] (REFGUID key, UINT32 v) { return SUCCEEDED (in->SetUINT32 (key, v)); };
        return SUCCEEDED (in->SetGUID (MF_MT_MAJOR_TYPE, MFMediaType_Audio)) && SUCCEEDED (in->SetGUID (MF_MT_SUBTYPE, MFAudioFormat_PCM)) && set (MF_MT_AUDIO_NUM_CHANNELS, (UINT32) channels)
               && set (MF_MT_AUDIO_SAMPLES_PER_SECOND, (UINT32) rate) && set (MF_MT_AUDIO_BITS_PER_SAMPLE, 16) && set (MF_MT_AUDIO_BLOCK_ALIGNMENT, (UINT32) (2 * channels))
               && set (MF_MT_AUDIO_AVG_BYTES_PER_SECOND, (UINT32) (2 * channels * rate)) && SUCCEEDED (writer->SetInputMediaType (stream, in.Get(), nullptr)) && SUCCEEDED (writer->BeginWriting());
    }

    bool write (const juce::AudioBuffer<float>& b, int n) override
    {
        if (other.empty())
            return put (b.getArrayOfReadPointers(), n);
        std::vector<std::vector<float>> y ((std::size_t) channels);
        const float* rows[2] {};
        for (std::size_t c = 0; c < y.size(); ++c)
        {
            other[c].add (b.getReadPointer ((int) c), (std::size_t) n, y[c]);
            rows[c] = y[c].data();
        }
        return put (rows, (int) y[0].size());
    }

    bool finish() override
    {
        if (! other.empty()) // its last samples are still waiting for what comes after them
        {
            juce::AudioBuffer<float> nothing (channels, (int) std::ceil (other[0].reach()) + 1);
            nothing.clear();
            if (! write (nothing, nothing.getNumSamples()))
                return false;
        }
        if (FAILED (writer->Finalize()))
            return false;
        writer.Reset();
        return comment.isEmpty() || (kind == "mp3" ? commentMp3 (file, comment, software) : commentM4a (file, comment));
    }

private:
    bool put (const float* const* x, int n)
    {
        for (int at = 0; at < n;)
        {
            const int count = juce::jmin (n - at, 1 << 15);
            ComPtr<IMFMediaBuffer> buffer;
            ComPtr<IMFSample> sample;
            BYTE* to = nullptr;
            const auto bytes = (DWORD) (2 * channels * count);
            if (FAILED (foundation->newBuffer (bytes, &buffer)) || FAILED (buffer->Lock (&to, nullptr, nullptr)))
                return false;
            auto* s = reinterpret_cast<std::int16_t*> (to);
            for (int i = 0; i < count; ++i)
                for (int c = 0; c < channels; ++c)
                {
                    // Two dice make the error of 16 bits a quiet, even noise.
                    const float dither = dice.nextFloat() - dice.nextFloat();
                    *s++ = (std::int16_t) juce::jlimit (-32768, 32767, juce::roundToInt (x[c][at + i] * 32767.0f + dither));
                }
            (void) buffer->Unlock();
            const auto time = [this] (std::int64_t frames) { return (LONGLONG) (frames * 10000000 / rate); };
            if (FAILED (buffer->SetCurrentLength (bytes)) || FAILED (foundation->newSample (&sample)) || FAILED (sample->AddBuffer (buffer.Get())) || FAILED (sample->SetSampleTime (time (written)))
                || FAILED (sample->SetSampleDuration (time (written + count) - time (written))) || FAILED (writer->WriteSample (stream, sample.Get())))
                return false;
            written += count;
            at += count;
        }
        return true;
    }
    const bool initialised;
    const Foundation* foundation = nullptr;
    juce::File file;
    juce::String kind, comment, software;
    int channels = 1, rate = 48000;
    std::vector<large::Resampler> other;
    ComPtr<IMFSinkWriter> writer;
    DWORD stream = 0;
    std::int64_t written = 0;
    juce::Random dice { 1 };
};
#endif
} // namespace

const juce::StringArray& SoundWriter::kinds()
{
    static const juce::StringArray all { "wav", "flac", "ogg", "mp3", "m4a" };
    return all;
}

std::unique_ptr<SoundWriter> SoundWriter::open (const juce::File& file, double rate, int channels, const std::unordered_map<juce::String, juce::String>& says, juce::String& problem)
{
    const auto kind = file.getFileExtension().trimCharactersAtStart (".").toLowerCase();
    const auto comment = told (says, juce::WavAudioFormat::riffInfoComment), software = told (says, juce::WavAudioFormat::riffInfoSoftware);
    problem = "The result cannot be written to " + file.getParentDirectory().getFullPathName();
   #if JUCE_WINDOWS
    if (kind == "mp3" || kind == "m4a")
    {
        auto w = std::make_unique<WindowsWriter>();
        if (w->begin (file, kind, rate, channels, comment, software))
            return w;
        problem = "This Windows has no encoder for " + kind.toUpperCase() + ", or the folder cannot be written to. Choose WAV, FLAC or OGG.";
        return nullptr;
    }
   #endif
    auto w = std::make_unique<JuceWriter>();
    std::unique_ptr<juce::OutputStream> stream = std::make_unique<juce::FileOutputStream> (file);
    if (! static_cast<juce::FileOutputStream&> (*stream).openedOk())
        return nullptr;
    auto options = juce::AudioFormatWriterOptions {}.withSampleRate (rate).withNumChannels (channels).withBitsPerSample (24);
    if (kind == "flac")
        w->writer = juce::FlacAudioFormat().createWriterFor (stream, options.withQualityOptionIndex (5));
    else if (kind == "ogg")
        w->writer = juce::OggVorbisAudioFormat().createWriterFor (stream, options.withQualityOptionIndex (10).withMetadataValues ({ { juce::OggVorbisAudioFormat::id3comment, comment }, { juce::OggVorbisAudioFormat::encoderName, software } }));
    else
        w->writer = juce::WavAudioFormat().createWriterFor (stream, options.withMetadataValues (says));
    if (w->writer == nullptr)
    {
        problem = "A sound at " + juce::String (rate / 1000.0, 1) + " kHz cannot be written as " + kind.toUpperCase() + ". Choose WAV.";
        return nullptr;
    }
    w->file = file;
    w->kind = kind;
    w->comment = comment;
    return w;
}
} // namespace zygote::voices
