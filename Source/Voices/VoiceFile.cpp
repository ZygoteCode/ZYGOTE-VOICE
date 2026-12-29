#include "Voices/VoiceFile.h"

namespace zygote::voices
{
std::array<double, 2> Report::distanceTo (const Report& other) const
{
    std::array<double, 2> d {};
    for (std::size_t p = 0; p < 2; ++p)
    {
        double sum = 0.0, mean = 0.0, count = 0.0;
        for (int pass = 0; pass < 2; ++pass) // the level of the whole is no colour
        {
            for (int b = 0; b < voice::kBands; ++b)
            {
                const double hz = voice::bandAxis().centre[(std::size_t) b];
                if (hz < 100.0 || hz > 10000.0)
                    continue;
                const auto i = (std::size_t) b + p * (std::size_t) voice::kBands;
                const double x = colour[i] - other.colour[i];
                if (pass == 0)
                {
                    mean += x;
                    count += 1.0;
                }
                else
                    sum += std::pow (x - mean / count, 2.0);
            }
        }
        d[p] = std::sqrt (sum / count);
    }
    return d;
}

namespace
{
constexpr int kSchema = 1;

template <typename T>
void put (juce::MemoryOutputStream& o, const std::vector<T>& v)
{
    o.writeInt ((int) v.size());
    o.write (v.data(), v.size() * sizeof (T));
}
template <typename T>
bool get (juce::MemoryInputStream& i, std::vector<T>& v, std::size_t expected)
{
    const int n = i.readInt();
    if (n != (int) expected || i.getNumBytesRemaining() < (juce::int64) (expected * sizeof (T)))
        return false;
    v.resize (expected);
    i.read (v.data(), (int) (expected * sizeof (T)));
    if constexpr (std::is_floating_point_v<T>)
        return std::all_of (v.begin(), v.end(), [] (T x) { return std::isfinite (x); });
    return true;
}
} // namespace

juce::MemoryBlock storeModel (const voice::VoiceModel& m)
{
    juce::MemoryOutputStream o;
    o.write ("ZVM3", 4);
    put (o, m.vector);
    put (o, m.matrix);
    put (o, m.doubt);
    o.write (m.seen.data(), sizeof (m.seen));
    o.write (m.middle.data(), sizeof (m.middle));
    o.writeInt (m.memory.count);
    put (o, m.memory.keys);
    put (o, m.memory.lengths);
    put (o, m.memory.heard);
    put (o, m.memory.rest);
    put (o, m.memory.steps);
    o.writeInt ((int) m.surface.size());
    put (o, m.surface);
    for (const double v : { m.normal.top, m.normal.mu, m.normal.sd, m.normal.clear, m.normal.clearSpread, m.normal.tilt, m.normal.tiltSpread, m.lowestHz, m.highestHz, m.seconds, m.voicedSeconds })
        o.writeDouble (v);
    return o.getMemoryBlock();
}

std::shared_ptr<const voice::VoiceModel> loadModel (const juce::MemoryBlock& data, std::shared_ptr<const voice::CoreNet> core)
{
    if (core == nullptr || data.getSize() < 64 || std::memcmp (data.getData(), "ZVM3", 4) != 0)
        return nullptr;
    juce::MemoryInputStream i (data, false);
    i.skipNextBytes (4);
    auto m = std::make_shared<voice::VoiceModel>();
    const auto n = (std::size_t) core->featureCount + 1;
    if (! get (i, m->vector, (std::size_t) core->voiceWidth) || ! get (i, m->matrix, (std::size_t) voice::kEnvelope * n) || ! get (i, m->doubt, n * (n + 1) / 2))
        return nullptr;
    if (i.getNumBytesRemaining() < (juce::int64) (sizeof (m->seen) + sizeof (m->middle) + sizeof (int)))
        return nullptr;
    i.read (m->seen.data(), (int) sizeof (m->seen));
    i.read (m->middle.data(), (int) sizeof (m->middle));
    auto& e = m->memory;
    e.count = i.readInt();
    if (e.count < 0 || e.count > voice::VoiceMemory::kMost || ! std::all_of (m->middle.begin(), m->middle.end(), [] (float x) { return std::isfinite (x); }))
        return nullptr;
    const auto count = (std::size_t) e.count, blocks = (std::size_t) e.blocks();
    if (! get (i, e.keys, count * (std::size_t) voice::kContent) || ! get (i, e.lengths, count) || ! get (i, e.heard, count) || ! get (i, e.rest, blocks * (std::size_t) (2 * voice::kEnvelope * voice::VoiceMemory::kBlock)) || ! get (i, e.steps, blocks * (std::size_t) (2 * voice::kEnvelope)))
        return nullptr;
    if (i.getNumBytesRemaining() < (juce::int64) sizeof (int))
        return nullptr;
    if (const int numbers = i.readInt(); numbers != 0 && ((std::size_t) std::max (numbers, 0) != n * (std::size_t) voice::kSurface || ! get (i, m->surface, (std::size_t) numbers)))
        return nullptr;
    if (i.getNumBytesRemaining() < (juce::int64) (11 * sizeof (double)))
        return nullptr;
    for (double* v : { &m->normal.top, &m->normal.mu, &m->normal.sd, &m->normal.clear, &m->normal.clearSpread, &m->normal.tilt, &m->normal.tiltSpread, &m->lowestHz, &m->highestHz, &m->seconds, &m->voicedSeconds })
    {
        *v = i.readDouble();
        if (! std::isfinite (*v))
            return nullptr;
    }
    m->normal.sd = std::max (m->normal.sd, 0.02);
    m->serial = voice::VoiceModel::nextSerial();
    m->core = core;
    m->steering = core->steer (m->vector.data());
    return m;
}

juce::Result VoiceFile::write (const juce::File& file, bool withRecordings) const
{
    auto* o = new juce::DynamicObject();
    const juce::var root (o);
    o->setProperty ("schema", "zygote-voice");
    o->setProperty ("schemaVersion", kSchema);
    o->setProperty ("id", id);
    o->setProperty ("name", name);
    o->setProperty ("kind", kind);
    o->setProperty ("notes", notes);
    o->setProperty ("created", created);
    o->setProperty ("appVersion", appVersion);
    o->setProperty ("networks", networks);
    juce::Array<juce::var> t;
    for (const auto& s : tags)
        t.add (s);
    o->setProperty ("tags", t);
    auto* c = new juce::DynamicObject();
    c->setProperty ("confirmed", consent.confirmed);
    c->setProperty ("person", consent.person);
    c->setProperty ("reason", consent.reason);
    c->setProperty ("date", consent.date);
    o->setProperty ("consent", juce::var (c));
    auto* r = new juce::DynamicObject();
    r->setProperty ("seconds", report.seconds);
    r->setProperty ("voicedSeconds", report.voicedSeconds);
    r->setProperty ("lowestHz", report.lowestHz);
    r->setProperty ("highestHz", report.highestHz);
    r->setProperty ("medianHz", report.medianHz);
    r->setProperty ("bandwidthHz", report.bandwidthHz);
    r->setProperty ("noiseDb", report.noiseDb);
    r->setProperty ("clipped", report.clipped);
    r->setProperty ("held", report.held);
    r->setProperty ("low", report.registers[0]);
    r->setProperty ("middle", report.registers[1]);
    r->setProperty ("high", report.registers[2]);
    r->setProperty ("measured", report.fit.measured);
    r->setProperty ("heldOut", report.fit.heldOut);
    r->setProperty ("common", report.fit.common);
    r->setProperty ("doubling", report.fit.doubling);
    juce::Array<juce::var> colour;
    for (const float shade : report.colour)
        colour.add (0.1 * juce::roundToInt (10.0f * shade));
    r->setProperty ("colour", colour);
    juce::Array<juce::var> a;
    for (const auto& s : report.advice)
        a.add (s);
    r->setProperty ("advice", a);
    o->setProperty ("report", juce::var (r));
    juce::Array<juce::var> list;
    for (const auto& s : recordings)
    {
        auto* d = new juce::DynamicObject();
        d->setProperty ("name", s.name);
        d->setProperty ("seconds", s.seconds);
        list.add (juce::var (d));
    }
    o->setProperty ("recordings", list);

    juce::ZipFile::Builder zip;
    const auto add = [&zip] (const void* data, std::size_t size, const juce::String& path, int level) { zip.addEntry (std::make_unique<juce::MemoryInputStream> (data, size, true), level, path, juce::Time::getCurrentTime()); };
    const auto text = juce::JSON::toString (root).toStdString();
    add (text.data(), text.size(), "voice.json", 6);
    for (std::size_t q = 0; q < models.size(); ++q)
        if (models[q].getSize() > 0)
            add (models[q].getData(), models[q].getSize(), "model" + juce::String ((int) q) + ".bin", 6);
    if (withRecordings)
        for (std::size_t k = 0; k < recordings.size(); ++k)
            if (recordings[k].flac.getSize() > 0)
                add (recordings[k].flac.getData(), recordings[k].flac.getSize(), "recording" + juce::String ((int) k) + ".flac", 0);

    juce::TemporaryFile temporary (file);
    {
        juce::FileOutputStream out (temporary.getFile());
        if (! out.openedOk() || ! zip.writeToStream (out, nullptr))
            return juce::Result::fail ("The voice could not be written to " + file.getFullPathName());
    }
    return temporary.overwriteTargetFileWithTemporary() ? juce::Result::ok() : juce::Result::fail ("The voice could not be written to " + file.getFullPathName());
}

juce::Result VoiceFile::read (const juce::File& file, VoiceFile& v, bool headerOnly)
{
    juce::ZipFile zip (file);
    const auto load = [&zip] (const juce::String& path, juce::MemoryBlock& out, juce::int64 limit) {
        const int i = zip.getIndexOfFileName (path);
        if (i < 0 || zip.getEntry (i)->uncompressedSize > limit)
            return false;
        const std::unique_ptr<juce::InputStream> s (zip.createStreamForEntry (i));
        out.reset();
        return s != nullptr && s->readIntoMemoryBlock (out) > 0;
    };
    juce::MemoryBlock text;
    if (! load ("voice.json", text, 1 << 20))
        return juce::Result::fail (file.getFileName() + " is no ZYGOTE VOICE voice.");
    const auto root = juce::JSON::parse (text.toString());
    if (root["schema"].toString() != "zygote-voice")
        return juce::Result::fail (file.getFileName() + " is no ZYGOTE VOICE voice.");
    if ((int) root["schemaVersion"] > kSchema)
        return juce::Result::fail (file.getFileName() + " was made with a newer version of ZYGOTE VOICE.");
    v = {};
    v.id = root["id"].toString();
    v.name = root["name"].toString().substring (0, 80);
    v.kind = root["kind"].toString();
    v.notes = root["notes"].toString();
    v.created = root["created"].toString();
    v.appVersion = root["appVersion"].toString();
    v.networks = root["networks"].toString();
    if (const auto* t = root["tags"].getArray())
        for (const auto& s : *t)
            v.tags.add (s.toString());
    const auto c = root["consent"];
    v.consent.confirmed = c["confirmed"];
    v.consent.person = c["person"].toString();
    v.consent.reason = c["reason"].toString();
    v.consent.date = c["date"].toString();
    const auto r = root["report"];
    v.report.seconds = r["seconds"];
    v.report.voicedSeconds = r["voicedSeconds"];
    v.report.lowestHz = r["lowestHz"];
    v.report.highestHz = r["highestHz"];
    v.report.medianHz = r["medianHz"];
    v.report.bandwidthHz = r["bandwidthHz"];
    v.report.noiseDb = r["noiseDb"];
    v.report.clipped = r["clipped"];
    v.report.held = r["held"];
    v.report.fit.measured = r["measured"];
    v.report.fit.heldOut = r["heldOut"];
    v.report.fit.common = r["common"];
    v.report.fit.doubling = r["doubling"];
    if (const auto* shades = r["colour"].getArray(); shades != nullptr && shades->size() == voice::kEnvelope)
        for (int i = 0; i < voice::kEnvelope; ++i)
            v.report.colour[(std::size_t) i] = juce::jlimit (-120.0f, 40.0f, (float) (double) (*shades)[i]);
    v.report.registers = { (double) r["low"], (double) r["middle"], (double) r["high"] };
    if (const auto* a = r["advice"].getArray())
        for (const auto& s : *a)
            v.report.advice.add (s.toString());
    if (const auto* list = root["recordings"].getArray())
        for (const auto& s : *list)
            v.recordings.push_back ({ s["name"].toString(), {}, (double) s["seconds"] });
    if (v.id.isEmpty() || v.recordings.size() > 10000)
        return juce::Result::fail (file.getFileName() + " is damaged.");
    if (! v.consent.valid())
        return juce::Result::fail (file.getFileName() + " was made without the confirmation that the voice may be used.");
    if (headerOnly)
        return juce::Result::ok();
    for (std::size_t q = 0; q < v.models.size(); ++q)
        (void) load ("model" + juce::String ((int) q) + ".bin", v.models[q], 64 << 20);
    for (std::size_t k = 0; k < v.recordings.size(); ++k)
        (void) load ("recording" + juce::String ((int) k) + ".flac", v.recordings[k].flac, (juce::int64) 1 << 30);
    return juce::Result::ok();
}

std::shared_ptr<const voice::VoiceSet> VoiceFile::forEngine (const std::array<voice::QualitySetup, (std::size_t) voice::kNumQualities>& setups, const juce::String& revision) const
{
    if (networks != revision)
        return nullptr;
    auto set = std::make_shared<voice::VoiceSet>();
    for (std::size_t q = 0; q < set->model.size(); ++q)
        set->model[q] = loadModel (models[q], setups[q].core);
    return set->model[1] != nullptr ? set : nullptr;
}
} // namespace zygote::voices
