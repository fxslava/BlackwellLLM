#pragma once
#include "q4_session.h"

namespace {
namespace q4_stage {
constexpr size_t mib = 1u << 20;
constexpr size_t records = 40 * 256;
constexpr size_t bank = records * Nvfp4Record::stride;
constexpr size_t dense_limit = 5389 * mib;
const std::string language = "model.language_model.";
const std::string ngram = language + "layers.1.ple.ple_embedding.";

size_t free_device() {
    size_t available, total;
    CUDA_CHECK_THROW(cudaMemGetInfo(&available, &total));
    return available;
}

size_t host_budget() {
    MEMORYSTATUSEX mem{};
    mem.dwLength = sizeof(mem);
    if (!GlobalMemoryStatusEx(&mem)) throw std::runtime_error("Memory counters unavailable");
    const auto available = (std::min)(mem.ullAvailPhys, mem.ullAvailPageFile);
    return available - (std::min<size_t>)(available, 8192*mib);
}

// Pinned export only. Independent check_q4_stage Integrity validates the index,
// digests and complete tensor partition before invoking this opt-in stage.
struct Weights {
    SafetensorsLoader loader;
    std::map<std::string,std::ifstream> files;
    std::map<std::string,blackwell::DeviceBuffer<Bf16>> dense;
    NgramHash hash{};
    float scale{};
    std::vector<NgramPart> parts;

    std::ifstream& file(const TensorEntry& t) {
        auto& f = files.try_emplace(t.file_path, t.file_path, std::ios::binary).first->second;
        if (!f) throw std::runtime_error("Cannot read " + t.file_path);
        return f;
    }

    template<class T>
    void read(const std::string& key, const char* dtype, T& data) {
        const auto& t = loader.get_tensor(ngram + key);
        if (t.dtype != dtype || t.byte_size != sizeof(T) ||
            !file(t).seekg(t.file_offset).read(reinterpret_cast<char*>(&data), sizeof(T)))
            throw std::runtime_error("Q4 metadata " + key);
    }

    explicit Weights(const std::string& root) : loader(root + "/model.safetensors.index.json") {
        read("layer_multipliers","I64",hash.multipliers);
        read("ngram_heads_vocab_sizes","I64",hash.sizes);
        read("ngram_heads_offsets","I64",hash.offsets);
        read("ngram_embedding.weight_scale","F32",scale);
        for (int i = 0; i < 128; ++i) {
            const auto& t = loader.get_tensor(ngram+"ngram_embedding.shard_"+std::to_string(i)+".weight");
            if (t.dtype != "F8_E4M3" || t.byte_size != 1250028*128) throw std::runtime_error(t.name);
            parts.push_back({t.file_path,t.file_offset,t.byte_size,128});
        }
        PinnedHostPool chunk(16*mib);
        size_t bytes = 0;
        for (const auto& key : loader.list_tensors()) {
            if ((!key.starts_with(language) && key != "lm_head.weight") ||
                key.starts_with(ngram) || key.find(".experts.") != std::string::npos) continue;
            const auto& t = loader.get_tensor(key);
            if (t.dtype != "BF16" || t.byte_size % 2 || t.byte_size > dense_limit - bytes)
                throw std::runtime_error("Invalid dense tensor " + key);
            auto& dst = dense[key];
            dst.allocate(t.byte_size/2);
            auto& f = file(t);
            f.seekg(t.file_offset);
            for (size_t pos = 0; pos < t.byte_size; pos += chunk.capacity()) {
                auto count = (std::min)(chunk.capacity(), t.byte_size-pos);
                if (!f.read(static_cast<char*>(chunk.base()), count)) throw std::runtime_error(key);
                CUDA_CHECK_THROW(cudaMemcpy(dst.get()+pos/2, chunk.base(), count, cudaMemcpyHostToDevice));
            }
            bytes += t.byte_size;
        }
        std::cout << "dense_bytes=" << bytes << std::endl;
    }

    void preload(size_t id, std::span<uint8_t> dst) {
        const auto prefix = language + "layers." + std::to_string(id/256) + ".mlp.experts." +
                            std::to_string(id%256) + ".";
        Nvfp4Record::Source source{};
        size_t p = 0;
        for (auto name : {"down", "gate", "up"}) {
            const auto proj = prefix + name + "_proj.";
            auto& f = file(loader.get_tensor(proj+"weight"));
            auto offset = [&](const char* field, size_t bytes) {
                const auto& t = loader.get_tensor(proj+field);
                if (&file(t) != &f || t.byte_size != bytes) throw std::runtime_error(t.name);
                return t.file_offset;
            };
            source[p++] = {&f,offset("weight",524288),offset("weight_scale",65536),
                           offset("input_scale",4),offset("weight_scale_2",4)};
        }
        Nvfp4Record::read(source, dst);
    }
};
} // namespace q4_stage

TEST(Q4Stage, Decoder) {
    using namespace q4_stage;
    const auto root = env_or("BLACKWELL_Q4_MODEL", "");
    if (root.empty()) GTEST_SKIP() << "Opt-in Q4 decoder";
    const auto directory = std::filesystem::current_path() / "out" / "q4-decoder";
    std::filesystem::create_directories(directory);
    constexpr int context = 64;
    constexpr size_t cache_bytes = 64*mib;
    const auto plan = plan_prefix({1,2048,records,16,Nvfp4Record::packed,
        Nvfp4Record::scales+Nvfp4Record::scalars,dense_limit,DecoderState::bytes(context),
        0,64*2048,1032*mib,2048*mib+96*mib+cache_bytes,host_budget(),free_device()});
    const auto start = std::chrono::steady_clock::now();
    Weights weights(root);
    ASSERT_GE(host_budget(), bank + cache_bytes + 96*mib);
    NgramReader reader;
    reader.configure(weights.parts, NgramMode::Hybrid, cache_bytes);
    ExclusiveExperts experts({records,256,Nvfp4Record::raw,bank,
        [&](size_t i, std::span<uint8_t> dst) { weights.preload(i,dst); }},plan.slots);
    DecoderSession session(context);
    const WeightLookup lookup = [&](const std::string& key) {
        const auto& w = weights.dense.at(key);
        return MixView<const Bf16>{w.get(),w.count()};
    };
    ASSERT_GE(free_device(), 1536*mib);
    std::cout << "init_ms=" << std::chrono::duration<double,std::milli>(
        std::chrono::steady_clock::now()-start).count() << " free_device=" << free_device()
        << " pinned=" << experts.pinned_bytes()+session.pinned_bytes() << std::endl;

    const std::array<uint32_t,4> ids{9707,11,1879,0};
    const std::span<const uint32_t> tokens(ids);
    auto run = [&](std::span<const uint32_t> chunk, const Trace& trace) {
        return session.run(chunk,reader,weights.hash,weights.scale,experts,lookup,trace);
    };
    int pos = 0;
    bool replay = false;
    const Trace capture = [&](int layer, const char* name, const void* ptr, size_t bytes) {
        const auto path = directory / (std::to_string(pos)+"_"+std::to_string(layer)+"_"+name+".bin");
        std::vector<char> data(bytes);
        CUDA_CHECK_THROW(cudaMemcpy(data.data(),ptr,bytes,cudaMemcpyDeviceToHost));
        if (replay) {
            std::vector<char> expected(bytes);
            if (!std::ifstream(path,std::ios::binary).read(expected.data(),bytes) || data != expected)
                throw std::runtime_error("Split replay mismatch " + path.string());
        } else if (!std::ofstream(path,std::ios::binary).write(data.data(),bytes)) {
            throw std::runtime_error("Cannot write " + path.string());
        }
        if (std::string_view(name) == "logits") ++pos;
    };
    run(tokens,capture);
    ASSERT_EQ(pos,4);
    ASSERT_EQ(session.position(),4u);
    session.reset();
    replay = true;
    pos = 0;
    run(tokens.first(1),capture);
    ASSERT_EQ(session.position(),1u);
    run(tokens.subspan(1,2),capture);
    ASSERT_EQ(session.position(),3u);
    bool interrupted = false;
    const Trace cancel = [&](int layer, const char* name, const void*, size_t) {
        if (layer == 39 && std::string_view(name) == "output") {
            interrupted = true;
            throw std::runtime_error("abort after KV and recurrence");
        }
    };
    EXPECT_THROW(run(tokens.last(1),cancel),std::runtime_error);
    ASSERT_TRUE(interrupted);
    ASSERT_EQ(session.position(),3u);
    run(tokens.last(1),capture);
    ASSERT_EQ(session.position(),4u);
    ASSERT_EQ(pos,4);
    const auto stats = experts.stats();
    PROCESS_MEMORY_COUNTERS memory{};
    ASSERT_TRUE(K32GetProcessMemoryInfo(GetCurrentProcess(), &memory, sizeof(memory)));
    std::cout << "replay=exact peak_ws=" << memory.PeakWorkingSetSize
              << " peak_commit=" << memory.PeakPagefileUsage << " free_device=" << free_device()
              << " hits=" << stats.hits << " misses=" << stats.misses
              << " evictions=" << stats.evictions << std::endl;
}
} // namespace
