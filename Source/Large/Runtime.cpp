#include "Large/Runtime.h"

#include "Large/Recipe.h"

#if defined(_WIN32)
 #define WIN32_LEAN_AND_MEAN
 #ifndef NOMINMAX
  #define NOMINMAX
 #endif
 #include <dxgi1_6.h>
 #include <windows.h>
 #include <wrl/client.h>
#endif

#define ORT_API_MANUAL_INIT
#include <onnxruntime_c_api.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <list>

namespace zygote::large
{
#if defined(_WIN32)
namespace
{
std::string narrow (const wchar_t* text)
{
    const int n = WideCharToMultiByte (CP_UTF8, 0, text, -1, nullptr, 0, nullptr, nullptr);
    std::string out ((std::size_t) std::max (0, n - 1), '\0');
    WideCharToMultiByte (CP_UTF8, 0, text, -1, out.data(), n, nullptr, nullptr);
    return out;
}

/** The table of functions for DirectML (dml_provider_factory.h, whose headers of DirectX this file does without). */
struct DmlApi
{
    OrtStatus*(ORT_API_CALL* append) (OrtSessionOptions* options, int card) NO_EXCEPTION;
};

template <typename T>
using Release = void (ORT_API_CALL*) (T*);

/** Something of ONNX Runtime that has to be given back. */
template <typename T>
class Held
{
public:
    explicit Held (Release<T> r) noexcept : release (r) {}
    ~Held()
    {
        if (p != nullptr)
            release (p);
    }
    Held (const Held&) = delete;
    Held& operator= (const Held&) = delete;
    Held (Held&& other) noexcept : p (std::exchange (other.p, nullptr)), release (other.release) {}
    Held& operator= (Held&&) = delete;
    T** put() noexcept { return &p; }
    T* get() const noexcept { return p; }

private:
    T* p = nullptr;
    Release<T> release;
};

struct Library
{
    HMODULE module = nullptr;
    const OrtApi* api = nullptr;
    const DmlApi* dml = nullptr;
    OrtEnv* environment = nullptr;
    std::string version;

    ~Library()
    {
        if (environment != nullptr)
            api->ReleaseEnv (environment);
        // The library stays: it holds threads and a graphics card, and does not survive being taken away under them.
    }

    /** True when all is well; otherwise the message of the library. */
    bool fine (OrtStatus* s, std::string& error) const
    {
        if (s == nullptr)
            return true;
        error = api->GetErrorMessage (s);
        api->ReleaseStatus (s);
        return false;
    }
};

/** A number of 16 bits as one of 32. */
float floatOf (std::uint16_t h) noexcept
{
    const std::uint32_t sign = (std::uint32_t) (h & 0x8000u) << 16, exponent = (h >> 10) & 0x1fu, rest = h & 0x3ffu;
    if (exponent == 0)
        return std::bit_cast<float> (sign | std::bit_cast<std::uint32_t> ((float) rest * 5.9604644775390625e-8f));
    return std::bit_cast<float> (sign | (exponent == 31 ? 0x7f800000u : (exponent + 112) << 23) | rest << 13);
}

/** Something that ONNX Runtime has worked out, wherever it lies. */
class OrtKept final : public Kept
{
public:
    explicit OrtKept (std::shared_ptr<const Library> l) : lib (std::move (l)), value (lib->api->ReleaseValue) {}
    std::shared_ptr<const Library> lib;
    std::vector<char> zeros; // only of a blank one, whose value lies here
    Held<OrtValue> value;
};

class OrtNetwork final : public Network
{
public:
    OrtNetwork (std::shared_ptr<const Library> l) : lib (std::move (l)), session (lib->api->ReleaseSession), memory (lib->api->ReleaseMemoryInfo), device (lib->api->ReleaseMemoryInfo) {}

    bool open (const std::filesystem::path& graph, const Runtime::Options& o, std::string& error)
    {
        const auto& api = *lib->api;
        Held<OrtSessionOptions> options (api.ReleaseSessionOptions);
        if (! lib->fine (api.CreateSessionOptions (options.put()), error) || ! lib->fine (api.SetSessionGraphOptimizationLevel (options.get(), ORT_ENABLE_ALL), error)
            || ! lib->fine (api.SetInterOpNumThreads (options.get(), 1), error) || ! lib->fine (api.SetSessionExecutionMode (options.get(), ORT_SEQUENTIAL), error)
            || ! lib->fine (api.SetIntraOpNumThreads (options.get(), o.threads), error)
            // No thread may turn round and round while it waits: the DAW needs the processor.
            || ! lib->fine (api.AddSessionConfigEntry (options.get(), "session.intra_op.allow_spinning", "0"), error))
            return false;
        for (const auto& [name, size] : o.sizes)
            if (! lib->fine (api.AddFreeDimensionOverrideByName (options.get(), name.c_str(), size), error))
                return false;
        if (o.card >= 0)
        {
            if (lib->dml == nullptr)
            {
                error = "This ONNX Runtime does not know graphics cards.";
                return false;
            }
            if (! lib->fine (api.DisableMemPattern (options.get()), error) || ! lib->fine (lib->dml->append (options.get(), o.card), error))
                return false;
        }
        if (! lib->fine (api.CreateSession (lib->environment, graph.c_str(), options.get(), session.put()), error) || ! lib->fine (api.CreateCpuMemoryInfo (OrtArenaAllocator, OrtMemTypeDefault, memory.put()), error)
            || (o.card >= 0 && ! lib->fine (api.CreateMemoryInfo ("DML", OrtDeviceAllocator, 0, OrtMemTypeDefault, device.put()), error)))
            return false;
        if (! lib->fine (api.GetAllocatorWithDefaultOptions (&allocator), error))
            return false;
        const auto names = [&] (auto count, auto name, std::vector<std::string>& to) {
            std::size_t n = 0;
            if (! lib->fine (count (session.get(), &n), error))
                return false;
            for (std::size_t i = 0; i < n; ++i)
            {
                char* text = nullptr;
                if (! lib->fine (name (session.get(), i, allocator, &text), error))
                    return false;
                to.emplace_back (text);
                (void) lib->fine (api.AllocatorFree (allocator, text), error);
            }
            return true;
        };
        if (! names (api.SessionGetInputCount, api.SessionGetInputName, inputs) || ! names (api.SessionGetOutputCount, api.SessionGetOutputName, outputs))
            return false;
        for (std::size_t i = 0; i < inputs.size(); ++i)
        {
            Held<OrtTypeInfo> type (api.ReleaseTypeInfo);
            const OrtTensorTypeAndShapeInfo* shape = nullptr;
            std::size_t count = 0;
            if (! lib->fine (api.SessionGetInputTypeInfo (session.get(), i, type.put()), error) || ! lib->fine (api.CastTypeInfoToTensorInfo (type.get(), &shape), error)
                || ! lib->fine (api.GetDimensionsCount (shape, &count), error))
                return false;
            std::vector<std::int64_t> sizes (count);
            ONNXTensorElementDataType kind {};
            if ((count > 0 && ! lib->fine (api.GetDimensions (shape, sizes.data(), count), error)) || ! lib->fine (api.GetTensorElementType (shape, &kind), error))
                return false;
            if (kind != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT && kind != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 && kind != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64)
            {
                error = "The graph wants numbers of a kind that is not known here.";
                return false;
            }
            kinds.push_back (kind);
            widths.push_back (count > 0 ? sizes.back() : 1);
            shapes.push_back (std::move (sizes));
        }
        return true;
    }

    std::int64_t width (const std::string& input) const override
    {
        const auto i = std::find (inputs.begin(), inputs.end(), input);
        return i == inputs.end() ? 0 : widths[(std::size_t) (i - inputs.begin())];
    }

    bool run (const std::vector<Array>& given, std::vector<Array>& answers, std::string& error) override
    {
        const auto& api = *lib->api;
        if (given.size() != inputs.size())
            return wants (inputs.size(), error);
        Values held;
        std::vector<const OrtValue*> values;
        std::vector<const char*> in, out;
        for (std::size_t i = 0; i < given.size(); ++i)
        {
            values.push_back (told (i, given[i], held, error));
            if (values.back() == nullptr)
                return false;
            in.push_back (inputs[i].c_str());
        }
        for (const auto& n : outputs)
            out.push_back (n.c_str());
        std::vector<OrtValue*> got (outputs.size(), nullptr);
        const bool ran = lib->fine (api.Run (session.get(), nullptr, in.data(), values.data(), in.size(), out.data(), out.size(), got.data()), error);
        std::vector<Held<OrtValue>> mine;
        for (auto* v : got)
        {
            mine.emplace_back (api.ReleaseValue);
            *mine.back().put() = v;
        }
        if (! ran)
            return false;
        answers.resize (got.size());
        for (std::size_t i = 0; i < got.size(); ++i)
            if (! numbersOf (got[i], answers[i], error))
                return false;
        return true;
    }

    bool run (const std::vector<Array>& given, const Recall& how, Memory& things, std::vector<Array>& answers, std::string& error) override
    {
        const auto& api = *lib->api;
        if (given.size() + things.size() != inputs.size())
            return wants (inputs.size(), error);
        if (how.spoken + how.renewed > outputs.size())
        {
            error = "The graph has only " + std::to_string (outputs.size()) + " answers.";
            return false;
        }
        Held<OrtIoBinding> bound (api.ReleaseIoBinding);
        if (! lib->fine (api.CreateIoBinding (session.get(), bound.put()), error))
            return false;
        Values held;
        for (std::size_t i = 0; i < inputs.size(); ++i)
        {
            const auto* v = i < given.size() ? told (i, given[i], held, error) : things[i - given.size()] == nullptr ? nullptr : static_cast<const OrtKept&> (*things[i - given.size()]).value.get();
            if (v == nullptr)
            {
                if (error.empty())
                    error = "The memory of the graph is not whole.";
                return false;
            }
            if (! lib->fine (api.BindInput (bound.get(), inputs[i].c_str(), v), error))
                return false;
        }
        for (std::size_t i = 0; i < how.spoken + how.renewed; ++i)
            if (! lib->fine (api.BindOutputToDevice (bound.get(), outputs[i].c_str(), i >= how.spoken && how.here && device.get() != nullptr ? device.get() : memory.get()), error))
                return false;
        if (! lib->fine (api.RunWithBinding (session.get(), nullptr, bound.get()), error))
            return false;
        OrtValue** got = nullptr;
        std::size_t count = 0;
        if (! lib->fine (api.GetBoundOutputValues (bound.get(), allocator, &got, &count), error))
            return false;
        bool good = count == how.spoken + how.renewed;
        answers.resize (how.spoken);
        if (things.size() < how.renewed)
            things.resize (how.renewed);
        for (std::size_t i = 0; i < count; ++i)
        {
            auto k = std::make_shared<OrtKept> (lib);
            *k->value.put() = got[i];
            if (i < how.spoken)
                good = good && numbersOf (got[i], answers[i], error);
            else if (good)
                things[i - how.spoken] = std::move (k);
        }
        if (got != nullptr)
            (void) lib->fine (api.AllocatorFree (allocator, got), error);
        if (! good && error.empty())
            error = "The graph has not answered as a whole.";
        return good;
    }

    std::shared_ptr<const Kept> blank (std::size_t input, std::string& error) override
    {
        if (input >= shapes.size())
            return nullptr;
        std::int64_t count = 1;
        for (const auto n : shapes[input])
            count *= n;
        if (count <= 0)
        {
            error = "The memory of the graph has no fixed size.";
            return nullptr;
        }
        auto k = std::make_shared<OrtKept> (lib);
        k->zeros.assign ((std::size_t) count * (kinds[input] == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ? 4 : kinds[input] == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 ? 2 : 8), 0);
        return lib->fine (lib->api->CreateTensorWithDataAsOrtValue (memory.get(), k->zeros.data(), k->zeros.size(), shapes[input].data(), shapes[input].size(), kinds[input], k->value.put()), error) ? k : nullptr;
    }

private:
    /** Values for one question, and the numbers of them that had to be made of floats. */
    struct Values
    {
        std::vector<Held<OrtValue>> held;
        std::list<std::vector<std::uint16_t>> halves;
        std::list<std::vector<std::int64_t>> whole;
    };

    static bool wants (std::size_t count, std::string& error)
    {
        error = "The graph wants " + std::to_string (count) + " inputs.";
        return false;
    }

    /** What the graph is given as this input; null with a message. */
    const OrtValue* told (std::size_t i, const Array& a, Values& v, std::string& error) const
    {
        std::int64_t count = 1;
        for (const auto n : a.shape)
            count *= n;
        if (count <= 0 || (std::size_t) count != a.data.size())
        {
            error = "An input has not as many numbers as its shape says.";
            return nullptr;
        }
        void* data = const_cast<float*> (a.data.data()); // the runtime only reads what is given
        std::size_t bytes = a.data.size() * sizeof (float);
        if (kinds[i] == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16)
        {
            auto& h = v.halves.emplace_back (a.data.size());
            std::transform (a.data.begin(), a.data.end(), h.begin(), halfOf);
            data = h.data();
            bytes = h.size() * sizeof (std::uint16_t);
        }
        else if (kinds[i] == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64)
        {
            auto& n = v.whole.emplace_back (a.data.size());
            std::transform (a.data.begin(), a.data.end(), n.begin(), [] (float f) { return (std::int64_t) std::llround (f); });
            data = n.data();
            bytes = n.size() * sizeof (std::int64_t);
        }
        v.held.emplace_back (lib->api->ReleaseValue);
        return lib->fine (lib->api->CreateTensorWithDataAsOrtValue (memory.get(), data, bytes, a.shape.data(), a.shape.size(), kinds[i], v.held.back().put()), error) ? v.held.back().get() : nullptr;
    }

    /** What lies in main memory as numbers. */
    bool numbersOf (OrtValue* v, Array& to, std::string& error) const
    {
        const auto& api = *lib->api;
        Held<OrtTensorTypeAndShapeInfo> info (api.ReleaseTensorTypeAndShapeInfo);
        ONNXTensorElementDataType type {};
        std::size_t dimensions = 0, count = 0;
        void* numbers = nullptr;
        if (! lib->fine (api.GetTensorTypeAndShape (v, info.put()), error) || ! lib->fine (api.GetTensorElementType (info.get(), &type), error)
            || ! lib->fine (api.GetDimensionsCount (info.get(), &dimensions), error) || ! lib->fine (api.GetTensorShapeElementCount (info.get(), &count), error))
            return false;
        if (type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT && type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 && type != ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE)
        {
            error = "The graph answers with something else than floats.";
            return false;
        }
        to.shape.resize (dimensions);
        if (! lib->fine (api.GetDimensions (info.get(), to.shape.data(), dimensions), error) || ! lib->fine (api.GetTensorMutableData (v, &numbers), error))
            return false;
        if (type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
            to.data.assign (static_cast<const float*> (numbers), static_cast<const float*> (numbers) + count);
        else
        {
            to.data.resize (count);
            if (type == ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE)
                std::transform (static_cast<const double*> (numbers), static_cast<const double*> (numbers) + count, to.data.begin(), [] (double v) { return (float) v; });
            else
                std::transform (static_cast<const std::uint16_t*> (numbers), static_cast<const std::uint16_t*> (numbers) + count, to.data.begin(), floatOf);
        }
        return true;
    }

    std::shared_ptr<const Library> lib;
    Held<OrtSession> session;
    Held<OrtMemoryInfo> memory, device; // main memory; the card, if it is one
    OrtAllocator* allocator = nullptr;
    std::vector<std::string> inputs, outputs;
    std::vector<ONNXTensorElementDataType> kinds; // of the numbers that it wants
    std::vector<std::vector<std::int64_t>> shapes;
    std::vector<std::int64_t> widths; // the last dimension of every input
};

class OrtRuntime final : public Runtime
{
public:
    explicit OrtRuntime (std::shared_ptr<const Library> l) : lib (std::move (l)) {}
    std::unique_ptr<Network> network (const std::filesystem::path& graph, const Options& options, std::string& error) const override
    {
        auto n = std::make_unique<OrtNetwork> (lib);
        return n->open (graph, options, error) ? std::move (n) : nullptr;
    }
    std::string version() const override { return lib->version; }

private:
    std::shared_ptr<const Library> lib;
};
} // namespace

std::shared_ptr<const Runtime> Runtime::open (const std::filesystem::path& library, std::string& error)
{
    if (! library.is_absolute())
    {
        error = "The place of ONNX Runtime has to be complete.";
        return nullptr;
    }
    auto lib = std::make_shared<Library>();
    // By its full path: Windows has a library of the same name and another version, and so may other plug-ins.
    lib->module = LoadLibraryExW (library.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (lib->module == nullptr)
    {
        error = "ONNX Runtime could not be opened (Windows error " + std::to_string (GetLastError()) + ").";
        return nullptr;
    }
    using Base = const OrtApiBase*(ORT_API_CALL*) ();
    const auto base = reinterpret_cast<Base> (reinterpret_cast<void*> (GetProcAddress (lib->module, "OrtGetApiBase")));
    const OrtApiBase* b = base != nullptr ? base() : nullptr;
    lib->api = b != nullptr ? b->GetApi (ORT_API_VERSION) : nullptr;
    if (lib->api == nullptr)
    {
        error = "This ONNX Runtime is older than the plug-in needs.";
        return nullptr;
    }
    lib->version = b->GetVersionString();
    if (! lib->fine (lib->api->CreateEnv (ORT_LOGGING_LEVEL_FATAL, "zygote", &lib->environment), error))
        return nullptr;
    // Nothing about what is done here is told to anybody.
    if (! lib->fine (lib->api->DisableTelemetryEvents (lib->environment), error))
        return nullptr;
    const void* dml = nullptr;
    std::string without;
    if (lib->fine (lib->api->GetExecutionProviderApi ("DML", ORT_API_VERSION, &dml), without))
        lib->dml = static_cast<const DmlApi*> (dml);
    return std::make_shared<OrtRuntime> (std::move (lib));
}

std::vector<Card> Runtime::cards()
{
    std::vector<Card> out;
    Microsoft::WRL::ComPtr<IDXGIFactory1> factory;
    if (FAILED (CreateDXGIFactory1 (IID_PPV_ARGS (&factory))))
        return out;
    Microsoft::WRL::ComPtr<IDXGIAdapter1> adapter;
    for (UINT i = 0; factory->EnumAdapters1 (i, adapter.ReleaseAndGetAddressOf()) != DXGI_ERROR_NOT_FOUND; ++i)
    {
        DXGI_ADAPTER_DESC1 d {};
        if (FAILED (adapter->GetDesc1 (&d)) || (d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0)
            continue;
        out.push_back ({ (int) i, narrow (d.Description), d.DedicatedVideoMemory });
    }
    std::stable_sort (out.begin(), out.end(), [] (const Card& a, const Card& b) { return a.memory > b.memory; });
    return out;
}

#else
std::shared_ptr<const Runtime> Runtime::open (const std::filesystem::path&, std::string& error)
{
    error = "The large engine needs Windows.";
    return nullptr;
}
std::vector<Card> Runtime::cards()
{
    return {};
}
#endif
} // namespace zygote::large
