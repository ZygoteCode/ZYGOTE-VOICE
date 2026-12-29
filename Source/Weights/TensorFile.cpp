#include "Weights/TensorFile.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <deque>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

namespace zygote::weights
{
namespace
{
constexpr std::uint64_t kLargestList = 128ull << 20; // pickle, directory or header
constexpr std::uint64_t kLargestTensor = 1ull << 33; // numbers
constexpr std::size_t kMostValues = 400'000; // the largest file in use has 15 000
constexpr int kDeepest = 24;

struct Refused : std::runtime_error
{
    using std::runtime_error::runtime_error;
};
[[noreturn]] void damaged() { throw Refused ("The file is damaged."); }

class FileSource : public Source
{
public:
    explicit FileSource (const std::filesystem::path& p) : file (p, std::ios::binary)
    {
        if (file)
        {
            file.seekg (0, std::ios::end);
            length = (std::uint64_t) std::max<std::streamoff> (0, file.tellg());
        }
    }
    std::uint64_t size() const override { return length; }
    bool read (std::uint64_t at, void* to, std::size_t bytes) const override
    {
        const std::scoped_lock lock (one);
        if (at > length || bytes > length - at)
            return false;
        file.clear();
        file.seekg ((std::streamoff) at);
        file.read (static_cast<char*> (to), (std::streamsize) bytes);
        return file.gcount() == (std::streamsize) bytes;
    }

private:
    mutable std::mutex one;
    mutable std::ifstream file;
    std::uint64_t length = 0;
};

class MemorySource : public Source
{
public:
    explicit MemorySource (std::vector<std::uint8_t> b) : bytes (std::move (b)) {}
    std::uint64_t size() const override { return bytes.size(); }
    bool read (std::uint64_t at, void* to, std::size_t n) const override
    {
        if (at > bytes.size() || n > bytes.size() - at)
            return false;
        if (n > 0)
            std::memcpy (to, bytes.data() + at, n);
        return true;
    }

private:
    std::vector<std::uint8_t> bytes;
};

std::vector<std::uint8_t> piece (const Source& s, std::uint64_t at, std::uint64_t bytes)
{
    if (bytes > kLargestList || at > s.size() || bytes > s.size() - at)
        damaged();
    std::vector<std::uint8_t> b ((std::size_t) bytes);
    if (! s.read (at, b.data(), b.size()))
        damaged();
    return b;
}

/** Numbers and texts one after the other, never beyond the end. Files and processors are little-endian. */
class Reader
{
public:
    explicit Reader (const std::vector<std::uint8_t>& bytes, std::size_t from = 0) : b (bytes), at (from) {}
    template <typename T>
    T take()
    {
        T v;
        need (sizeof (T));
        std::memcpy (&v, b.data() + at, sizeof (T));
        at += sizeof (T);
        return v;
    }
    std::string text (std::uint64_t n)
    {
        need (n);
        std::string s (reinterpret_cast<const char*> (b.data()) + at, (std::size_t) n);
        at += (std::size_t) n;
        return s;
    }
    std::string line()
    {
        const auto end = std::find (b.begin() + (std::ptrdiff_t) at, b.end(), (std::uint8_t) '\n');
        if (end == b.end())
            damaged();
        auto s = text ((std::uint64_t) (end - b.begin()) - at);
        ++at;
        return s;
    }
    void skip (std::uint64_t n)
    {
        need (n);
        at += (std::size_t) n;
    }
    [[nodiscard]] std::size_t position() const noexcept { return at; }

private:
    void need (std::uint64_t n) const
    {
        if (n > b.size() - at)
            damaged();
    }
    const std::vector<std::uint8_t>& b;
    std::size_t at;
};

// ---------------------------------------------------------------------------------------------------------------- the archive

struct Entry
{
    std::uint64_t start = 0, size = 0;
};
using Directory = std::unordered_map<std::string, Entry>;

Directory directoryOf (const Source& s)
{
    const auto tail = std::min<std::uint64_t> (s.size(), 65535 + 22 + 20);
    const auto end = piece (s, s.size() - tail, tail);
    std::ptrdiff_t at = (std::ptrdiff_t) end.size() - 22;
    const auto marked = [&end] (std::ptrdiff_t i, std::uint32_t mark) { return i >= 0 && (std::size_t) i + 4 <= end.size() && std::memcmp (end.data() + i, &mark, 4) == 0; };
    while (at >= 0 && ! marked (at, 0x06054b50))
        --at;
    if (at < 0)
        damaged();
    Reader r (end, (std::size_t) at + 8);
    (void) r.take<std::uint16_t>();
    std::uint64_t entries = r.take<std::uint16_t>(), size = r.take<std::uint32_t>(), start = r.take<std::uint32_t>();
    if (marked (at - 20, 0x07064b50)) // larger than the old format can say
    {
        Reader where (end, (std::size_t) (at - 20) + 8);
        const auto record = piece (s, where.take<std::uint64_t>(), 56);
        Reader z (record);
        if (z.take<std::uint32_t>() != 0x06064b50)
            damaged();
        z.skip (28);
        entries = z.take<std::uint64_t>();
        size = z.take<std::uint64_t>();
        start = z.take<std::uint64_t>();
    }
    const auto list = piece (s, start, size);
    Reader c (list);
    Directory out;
    for (std::uint64_t i = 0; i < entries; ++i)
    {
        if (c.take<std::uint32_t>() != 0x02014b50)
            damaged();
        c.skip (4);
        const auto flags = c.take<std::uint16_t>(), method = c.take<std::uint16_t>();
        c.skip (8);
        std::uint64_t packed = c.take<std::uint32_t>(), plain = c.take<std::uint32_t>();
        const auto nameSize = c.take<std::uint16_t>(), extraSize = c.take<std::uint16_t>(), remark = c.take<std::uint16_t>();
        c.skip (8);
        std::uint64_t local = c.take<std::uint32_t>();
        auto name = c.text (nameSize);
        const auto extraEnd = c.position() + extraSize;
        while (c.position() + 4 <= extraEnd)
        {
            const auto id = c.take<std::uint16_t>(), n = c.take<std::uint16_t>();
            const auto next = c.position() + n;
            if (id == 1)
                for (auto* v : { &plain, &packed, &local })
                    if (*v == 0xffffffffu && c.position() + 8 <= next)
                        *v = c.take<std::uint64_t>();
            if (next < c.position())
                damaged();
            c.skip (next - c.position());
        }
        if (c.position() > extraEnd)
            damaged();
        c.skip (extraEnd - c.position() + remark);
        if (method != 0 || (flags & 1) != 0 || packed != plain)
            throw Refused ("The archive is packed in a way that weights are not.");
        const auto head = piece (s, local, 30);
        Reader h (head);
        if (h.take<std::uint32_t>() != 0x04034b50)
            damaged();
        h.skip (22);
        const std::uint64_t names = h.take<std::uint16_t>(), extras = h.take<std::uint16_t>();
        const Entry e { local + 30 + names + extras, plain };
        if (e.start > s.size() || e.size > s.size() - e.start)
            damaged();
        out.insert_or_assign (std::move (name), e);
    }
    return out;
}

// ------------------------------------------------------------------------------------------------------------------ the list

struct Value
{
    enum class Kind
    {
        mark, none, integer, real, text, list, table, name, storage, tensor
    };
    Kind kind = Kind::none;
    std::int64_t integer = 0;
    double real = 0.0;
    std::string text;
    std::vector<Value*> items; // table: key, value, key, value
    Tensor tensor;
    std::uint64_t numbers = 0; // of a storage
};
using Kind = Value::Kind;

/** The number type that a storage of PyTorch has by its name; false for everything else. */
bool typeOf (std::string_view name, Number& n)
{
    static const std::unordered_map<std::string_view, Number> known {
        { "torch DoubleStorage", Number::f64 }, { "torch FloatStorage", Number::f32 }, { "torch HalfStorage", Number::f16 }, { "torch BFloat16Storage", Number::bf16 }, { "torch LongStorage", Number::i64 },
        { "torch IntStorage", Number::i32 }, { "torch ShortStorage", Number::i16 }, { "torch CharStorage", Number::i8 }, { "torch ByteStorage", Number::u8 }, { "torch BoolStorage", Number::boolean }
    };
    const auto i = known.find (name);
    if (i == known.end())
        return false;
    n = i->second;
    return true;
}

/** Reads the list of an archive. A stack, a memory, and the few words that weights need. */
class ListReader
{
public:
    ListReader (const std::vector<std::uint8_t>& pickle, const Directory& d, std::string root) : r (pickle), files (d), folder (std::move (root)) {}

    const Value& run()
    {
        for (;;)
        {
            const auto word = r.take<std::uint8_t>();
            switch (word)
            {
                case 0x80: r.skip (1); break;                                      // protocol
                case 0x95: r.skip (8); break;                                      // frame
                case '.': return *pop();
                case '(': push (Kind::mark); break;
                case '0': (void) pop(); break;
                case '2': stack.push_back (top()); break;
                case 'N': push (Kind::none); break;
                case 0x88: number (1); break;
                case 0x89: number (0); break;
                case 'K': number (r.take<std::uint8_t>()); break;
                case 'M': number (r.take<std::uint16_t>()); break;
                case 'J': number (r.take<std::int32_t>()); break;
                case 0x8a: number (longNumber (r.take<std::uint8_t>())); break;
                case 'G': push (Kind::real)->real = std::bit_cast<double> (swapped (r.take<std::uint64_t>())); break;
                case 'X': case 'B': text (r.take<std::uint32_t>()); break;
                case 0x8c: case 'C': case 'U': text (r.take<std::uint8_t>()); break;
                case 0x8d: case 0x8e: text (r.take<std::uint64_t>()); break;
                case '}': push (Kind::table); break;
                case ']': case ')': push (Kind::list); break;
                case 't': { auto items = sinceMark(); push (Kind::list)->items = std::move (items); break; }
                case 'l': { auto items = sinceMark(); push (Kind::list)->items = std::move (items); break; }
                case 0x85: tuple (1); break;
                case 0x86: tuple (2); break;
                case 0x87: tuple (3); break;
                case 'a': { auto* v = pop(); of (top(), Kind::list)->items.push_back (v); break; }
                case 'e': { const auto items = sinceMark(); auto& l = of (top(), Kind::list)->items; l.insert (l.end(), items.begin(), items.end()); break; }
                case 's': { auto* v = pop(); auto* k = pop(); auto& t = of (top(), Kind::table)->items; t.push_back (k); t.push_back (v); break; }
                case 'u':
                {
                    const auto items = sinceMark();
                    if (items.size() % 2 != 0)
                        damaged();
                    auto& t = of (top(), Kind::table)->items;
                    t.insert (t.end(), items.begin(), items.end());
                    break;
                }
                case 'q': memory[r.take<std::uint8_t>()] = top(); break;
                case 'r': memory[r.take<std::uint32_t>()] = top(); break;
                case 0x94: memory[(std::uint32_t) memory.size()] = top(); break;
                case 'h': recall (r.take<std::uint8_t>()); break;
                case 'j': recall (r.take<std::uint32_t>()); break;
                case 'c': { auto m = r.line(); name (m + " " + r.line()); break; }
                case 0x93: { const auto n = of (pop(), Kind::text)->text; name (of (pop(), Kind::text)->text + " " + n); break; }
                case 'Q': storage(); break;
                case 'R': call(); break;
                case 'b': (void) pop(); (void) top(); break;                       // state of a table: remarks for programmers
                default: throw Refused ("The file holds more than numbers and is not opened.");
            }
        }
    }

private:
    Value* make (Kind k)
    {
        if (pool.size() >= kMostValues)
            throw Refused ("The list of this file has no end.");
        pool.emplace_back().kind = k;
        return &pool.back();
    }
    Value* push (Kind k)
    {
        stack.push_back (make (k));
        return stack.back();
    }
    Value* top()
    {
        if (stack.empty() || stack.back()->kind == Kind::mark)
            damaged();
        return stack.back();
    }
    Value* pop()
    {
        auto* v = top();
        stack.pop_back();
        return v;
    }
    static Value* of (Value* v, Kind k)
    {
        if (v->kind != k)
            damaged();
        return v;
    }
    std::vector<Value*> sinceMark()
    {
        auto i = stack.end();
        while (i != stack.begin() && (*std::prev (i))->kind != Kind::mark)
            --i;
        if (i == stack.begin())
            damaged();
        std::vector<Value*> items (i, stack.end());
        stack.erase (std::prev (i), stack.end());
        return items;
    }
    void tuple (int n)
    {
        std::vector<Value*> items ((std::size_t) n);
        for (int i = n; --i >= 0;)
            items[(std::size_t) i] = pop();
        push (Kind::list)->items = std::move (items);
    }
    void number (std::int64_t v) { push (Kind::integer)->integer = v; }
    void text (std::uint64_t n) { push (Kind::text)->text = r.text (n); }
    void recall (std::uint32_t i)
    {
        const auto v = memory.find (i);
        if (v == memory.end())
            damaged();
        stack.push_back (v->second);
    }
    static std::uint64_t swapped (std::uint64_t v) noexcept
    {
        std::uint64_t o = 0;
        for (int i = 0; i < 8; ++i)
            o = (o << 8) | ((v >> (8 * i)) & 0xff);
        return o;
    }
    std::int64_t longNumber (std::uint8_t n)
    {
        if (n > 8)
            damaged();
        std::uint64_t v = 0;
        std::uint8_t last = 0;
        for (int i = 0; i < n; ++i)
            v |= (std::uint64_t) (last = r.take<std::uint8_t>()) << (8 * i);
        if (n > 0 && n < 8 && (last & 0x80) != 0)
            v |= ~0ull << (8 * n);
        return (std::int64_t) v;
    }
    void name (const std::string& n)
    {
        Number unused;
        if (n != "collections OrderedDict" && n != "torch._utils _rebuild_tensor_v2" && n != "torch._utils _rebuild_tensor" && n != "torch._utils _rebuild_parameter" && ! typeOf (n, unused))
            throw Refused ("The file wants to start \"" + n.substr (0, 80) + "\" and is not opened.");
        push (Kind::name)->text = n;
    }
    /** ("storage", type, key, place, numbers) */
    void storage()
    {
        const auto* id = of (pop(), Kind::list);
        Number type;
        if (id->items.size() < 5 || id->items[0]->text != "storage" || id->items[1]->kind != Kind::name || ! typeOf (id->items[1]->text, type) || id->items[2]->kind != Kind::text || id->items[4]->kind != Kind::integer)
            damaged();
        const auto f = files.find (folder + "data/" + id->items[2]->text);
        const auto numbers = id->items[4]->integer;
        if (f == files.end() || numbers < 0 || (std::uint64_t) numbers > f->second.size / sizeOf (type))
            damaged();
        auto* v = push (Kind::storage);
        v->tensor.type = type;
        v->tensor.start = f->second.start;
        v->numbers = (std::uint64_t) numbers;
    }
    void call()
    {
        const auto* given = of (pop(), Kind::list);
        const auto what = of (pop(), Kind::name)->text;
        const auto& a = given->items;
        if (what == "collections OrderedDict")
        {
            auto* t = make (Kind::table);
            if (! a.empty())
                for (auto* p : of (a[0], Kind::list)->items)
                {
                    if (of (p, Kind::list)->items.size() != 2)
                        damaged();
                    t->items.insert (t->items.end(), p->items.begin(), p->items.end());
                }
            stack.push_back (t);
        }
        else if (what == "torch._utils _rebuild_parameter")
        {
            if (a.empty())
                damaged();
            stack.push_back (of (a[0], Kind::tensor));
        }
        else if (what.starts_with ("torch._utils _rebuild_tensor"))
        {
            if (a.size() < 4)
                damaged();
            const auto* s = of (a[0], Kind::storage);
            const auto& shape = of (a[2], Kind::list)->items;
            const auto& stride = of (a[3], Kind::list)->items;
            const auto offset = of (a[1], Kind::integer)->integer;
            if (offset < 0 || shape.size() != stride.size() || shape.size() > 8)
                damaged();
            auto* v = push (Kind::tensor);
            v->tensor.type = s->tensor.type;
            std::uint64_t count = 1, last = (std::uint64_t) offset;
            for (std::size_t i = 0; i < shape.size(); ++i)
            {
                const auto n = of (shape[i], Kind::integer)->integer, step = of (stride[i], Kind::integer)->integer;
                if (n < 0 || step < 0 || (std::uint64_t) n > kLargestTensor || (std::uint64_t) step > kLargestTensor)
                    damaged();
                count = std::min (count * (std::uint64_t) n, kLargestTensor + 1);
                if (n > 0)
                    last = std::min (last + (std::uint64_t) (n - 1) * (std::uint64_t) std::min<std::int64_t> (step, 1 << 30), kLargestTensor + 1);
                v->tensor.shape.push_back (n);
                v->tensor.stride.push_back (step);
            }
            if (count > kLargestTensor || (count > 0 && last >= s->numbers))
                damaged();
            v->tensor.start = s->tensor.start + (std::uint64_t) offset * sizeOf (s->tensor.type);
        }
        else
            damaged();
    }

    Reader r;
    const Directory& files;
    std::string folder;
    std::deque<Value> pool;
    std::vector<Value*> stack;
    std::unordered_map<std::uint32_t, Value*> memory;
};

/** Tables in tables become names with points. */
void collect (const Value& v, const std::string& name, int depth, std::size_t& seen, std::vector<Tensor>& tensors, std::vector<Note>& notes)
{
    if (depth > kDeepest || ++seen > kMostValues)
        throw Refused ("The list of this file has no end.");
    const auto under = [&name] (const std::string& key) { return name.empty() ? key : name + "." + key; };
    switch (v.kind)
    {
        case Kind::tensor:
            tensors.push_back (v.tensor);
            tensors.back().name = name;
            break;
        case Kind::integer: notes.push_back ({ name, v.integer }); break;
        case Kind::real: notes.push_back ({ name, v.real }); break;
        case Kind::text: notes.push_back ({ name, v.text }); break;
        case Kind::list:
            for (std::size_t i = 0; i < v.items.size(); ++i)
                collect (*v.items[i], under (std::to_string (i)), depth + 1, seen, tensors, notes);
            break;
        case Kind::table:
            for (std::size_t i = 0; i + 1 < v.items.size(); i += 2)
            {
                const auto& k = *v.items[i];
                collect (*v.items[i + 1], under (k.kind == Kind::text ? k.text : std::to_string (k.integer)), depth + 1, seen, tensors, notes);
            }
            break;
        case Kind::none:
        case Kind::mark:
        case Kind::name:
        case Kind::storage: break;
    }
}

// --------------------------------------------------------------------------------------------------------------- safetensors

/** The header of safetensors: a table of tables, with no more of JSON than that needs. */
class HeaderReader
{
public:
    HeaderReader (const std::vector<std::uint8_t>& json, std::uint64_t dataStart, std::uint64_t dataSize) : b (json), start (dataStart), size (dataSize) {}

    void run (std::vector<Tensor>& tensors, std::vector<Note>& notes)
    {
        table ([&] (const std::string& name) {
            if (name == "__metadata__")
                return table ([&] (const std::string& key) { notes.push_back ({ key, text() }); });
            Tensor t;
            t.name = name;
            std::string type;
            std::vector<std::int64_t> place;
            table ([&] (const std::string& key) {
                if (key == "dtype") type = text();
                else if (key == "shape") t.shape = numbers();
                else if (key == "data_offsets") place = numbers();
                else damaged();
            });
            static const std::unordered_map<std::string_view, Number> known { { "F64", Number::f64 }, { "F32", Number::f32 }, { "F16", Number::f16 }, { "BF16", Number::bf16 }, { "I64", Number::i64 },
                                                                              { "I32", Number::i32 }, { "I16", Number::i16 }, { "I8", Number::i8 }, { "U8", Number::u8 }, { "BOOL", Number::boolean } };
            const auto k = known.find (type);
            if (k == known.end())
                throw Refused ("The file holds numbers of a kind that is not known here.");
            t.type = k->second;
            std::uint64_t count = 1;
            t.stride.assign (t.shape.size(), 1);
            for (std::size_t i = t.shape.size(); i-- > 0;)
            {
                t.stride[i] = (std::int64_t) count;
                if ((std::uint64_t) t.shape[i] > kLargestTensor || (count *= (std::uint64_t) t.shape[i]) > kLargestTensor)
                    damaged();
            }
            if (place.size() != 2 || place[0] > place[1] || (std::uint64_t) place[1] > size || (std::uint64_t) (place[1] - place[0]) != count * sizeOf (t.type))
                damaged();
            t.start = start + (std::uint64_t) place[0];
            tensors.push_back (std::move (t));
        });
    }

private:
    void space()
    {
        while (at < b.size() && (b[at] == ' ' || b[at] == '\n' || b[at] == '\r' || b[at] == '\t'))
            ++at;
    }
    bool next (char c)
    {
        space();
        if (at < b.size() && b[at] == (std::uint8_t) c)
        {
            ++at;
            return true;
        }
        return false;
    }
    void must (char c)
    {
        if (! next (c))
            damaged();
    }
    std::string text()
    {
        must ('"');
        std::string s;
        for (;;)
        {
            if (at >= b.size())
                damaged();
            const char c = (char) b[at++];
            if (c == '"')
                return s;
            if (c != '\\')
            {
                s += c;
                continue;
            }
            if (at >= b.size())
                damaged();
            const char e = (char) b[at++];
            if (e == 'u') // names of tensors do not need it; the place stays recognisable
            {
                at += 4;
                s += '?';
            }
            else
                s += e == 'n' ? '\n' : e == 't' ? '\t' : e;
        }
    }
    std::vector<std::int64_t> numbers()
    {
        std::vector<std::int64_t> v;
        must ('[');
        if (next (']'))
            return v;
        do
        {
            space();
            std::int64_t n = 0;
            const auto first = at;
            for (; at < b.size() && b[at] >= '0' && b[at] <= '9'; ++at)
                if ((n = n * 10 + (b[at] - '0')) > (1ll << 48))
                    damaged();
            if (at == first || v.size() >= 8)
                damaged();
            v.push_back (n);
        } while (next (','));
        must (']');
        return v;
    }
    template <typename Each>
    void table (Each&& each)
    {
        must ('{');
        if (next ('}'))
            return;
        do
        {
            const auto key = text();
            must (':');
            each (key);
        } while (next (','));
        must ('}');
    }

    const std::vector<std::uint8_t>& b;
    std::uint64_t start, size;
    std::size_t at = 0;
};

float ofHalf (std::uint16_t h) noexcept
{
    const std::uint32_t sign = (std::uint32_t) (h & 0x8000) << 16, e = (h >> 10) & 31, m = h & 1023;
    if (e == 0) // zero and the numbers below the smallest normal one
        return (sign != 0 ? -1.0f : 1.0f) * (float) m * 5.9604644775390625e-8f;
    return std::bit_cast<float> (sign | (e == 31 ? 0x7f800000u : (e + 112) << 23) | (m << 13));
}

template <typename T, typename F>
void convert (const std::vector<std::uint8_t>& raw, std::vector<float>& out, F&& f)
{
    for (std::size_t i = 0; i < out.size(); ++i)
    {
        T v;
        std::memcpy (&v, raw.data() + i * sizeof (T), sizeof (T));
        out[i] = (float) f (v);
    }
}
} // namespace

std::shared_ptr<const Source> fromFile (const std::filesystem::path& file) { return std::make_shared<FileSource> (file); }
std::shared_ptr<const Source> fromMemory (std::vector<std::uint8_t> bytes) { return std::make_shared<MemorySource> (std::move (bytes)); }

std::size_t sizeOf (Number n) noexcept
{
    switch (n)
    {
        case Number::f64: case Number::i64: return 8;
        case Number::f32: case Number::i32: return 4;
        case Number::f16: case Number::bf16: case Number::i16: return 2;
        case Number::i8: case Number::u8: case Number::boolean: return 1;
    }
    return 1;
}

std::uint64_t Tensor::count() const noexcept
{
    std::uint64_t n = 1;
    for (const auto s : shape)
        n *= (std::uint64_t) s;
    return n;
}

std::unique_ptr<const TensorFile> TensorFile::open (std::shared_ptr<const Source> source, std::string& error)
{
    auto f = std::make_unique<TensorFile>();
    try
    {
        std::uint8_t head[9] {};
        if (source == nullptr || source->size() < 16 || ! source->read (0, head, sizeof (head)))
            throw Refused ("There is no such file, or nothing in it.");
        std::uint64_t length = 0;
        std::memcpy (&length, head, 8);
        if (std::memcmp (head, "PK\3\4", 4) == 0)
        {
            const auto files = directoryOf (*source);
            const auto list = std::find_if (files.begin(), files.end(), [] (const auto& e) { return e.first == "data.pkl" || e.first.ends_with ("/data.pkl"); });
            if (list == files.end())
                throw Refused ("This archive holds no weights.");
            const auto folder = list->first.substr (0, list->first.size() - 8);
            if (const auto order = files.find (folder + "byteorder"); order != files.end())
                if (const auto o = piece (*source, order->second.start, std::min<std::uint64_t> (order->second.size, 16)); std::string (o.begin(), o.end()) != "little")
                    throw Refused ("The numbers of this file are written for another kind of processor.");
            const auto pickle = piece (*source, list->second.start, list->second.size);
            ListReader r (pickle, files, folder);
            std::size_t seen = 0;
            collect (r.run(), {}, 0, seen, f->all, f->remarks);
        }
        else if (head[8] == '{' && length >= 2 && length <= std::min (kLargestList, source->size() - 8))
        {
            const auto json = piece (*source, 8, length);
            HeaderReader (json, 8 + length, source->size() - 8 - length).run (f->all, f->remarks);
        }
        else
            throw Refused ("This is no file of weights that is known here.");
    }
    catch (const std::exception& e)
    {
        error = e.what();
        return nullptr;
    }
    f->source = std::move (source);
    return f;
}

const Tensor* TensorFile::find (std::string_view name) const noexcept
{
    const auto i = std::find_if (all.begin(), all.end(), [&] (const Tensor& t) { return t.name == name; });
    return i == all.end() ? nullptr : &*i;
}

const Note* TensorFile::note (std::string_view name) const noexcept
{
    const auto i = std::find_if (remarks.begin(), remarks.end(), [&] (const Note& n) { return n.name == name; });
    return i == remarks.end() ? nullptr : &*i;
}

bool TensorFile::read (const Tensor& t, std::vector<float>& out) const
{
    // The stretch of the file from the first to the last number, then the order that the strides ask for.
    const auto count = t.count();
    out.clear();
    if (count == 0)
        return true;
    std::uint64_t last = 0, expected = 1;
    bool inOrder = true;
    for (std::size_t i = t.shape.size(); i-- > 0;)
    {
        last += (std::uint64_t) (t.shape[i] - 1) * (std::uint64_t) t.stride[i];
        inOrder = inOrder && (t.shape[i] == 1 || (std::uint64_t) t.stride[i] == expected);
        expected *= (std::uint64_t) t.shape[i];
    }
    const auto bytes = (last + 1) * sizeOf (t.type);
    if (t.start > source->size() || bytes > source->size() - t.start)
        return false;
    std::vector<std::uint8_t> raw ((std::size_t) bytes);
    if (! source->read (t.start, raw.data(), raw.size()))
        return false;
    std::vector<float> line ((std::size_t) last + 1);
    const auto same = [] (auto v) { return v; };
    switch (t.type)
    {
        case Number::f64: convert<double> (raw, line, same); break;
        case Number::f32: convert<float> (raw, line, same); break;
        case Number::f16: convert<std::uint16_t> (raw, line, ofHalf); break;
        case Number::bf16: convert<std::uint16_t> (raw, line, [] (std::uint16_t v) { return std::bit_cast<float> ((std::uint32_t) v << 16); }); break;
        case Number::i64: convert<std::int64_t> (raw, line, same); break;
        case Number::i32: convert<std::int32_t> (raw, line, same); break;
        case Number::i16: convert<std::int16_t> (raw, line, same); break;
        case Number::i8: convert<std::int8_t> (raw, line, same); break;
        case Number::u8: case Number::boolean: convert<std::uint8_t> (raw, line, same); break;
    }
    if (inOrder)
    {
        out = std::move (line);
        return true;
    }
    out.resize ((std::size_t) count);
    std::vector<std::int64_t> index (t.shape.size(), 0);
    std::uint64_t from = 0;
    for (auto& v : out)
    {
        v = line[(std::size_t) from];
        for (std::size_t d = index.size(); d-- > 0;)
        {
            from += (std::uint64_t) t.stride[d];
            if (++index[d] < t.shape[d])
                break;
            from -= (std::uint64_t) t.stride[d] * (std::uint64_t) t.shape[d];
            index[d] = 0;
        }
    }
    return true;
}
} // namespace zygote::weights
