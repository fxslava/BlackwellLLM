#pragma once
#include <iomanip>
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
    const bool numpy = env_or("BLACKWELL_Q4_NUMPY", "") == "1";
    if (numpy) { ASSERT_NE(env_or("BLACKWELL_Q4_BASELINE",""), "1"); }
    const auto directory = std::filesystem::current_path() / "out" /
                           (numpy ? "q4-portable" : "q4-decoder");
    std::cout << "capture=" << directory << std::endl;
    std::filesystem::create_directories(directory);
    constexpr int context = 64;
    const auto policy = env_or("BLACKWELL_Q4_PLE", "hybrid");
    ASSERT_TRUE(policy == "ssd" || policy == "ram" || policy == "hybrid");
    const auto mode = policy == "ssd" ? NgramMode::Ssd :
                      policy == "ram" ? NgramMode::Ram : NgramMode::Hybrid;
    const size_t cache_bytes = mode == NgramMode::Ssd ? 0 :
                               mode == NgramMode::Ram ? 128ull*1250028*128 : 64*mib;
    const bool async = env_or("BLACKWELL_Q4_ASYNC","") == "1";
    const bool routes = env_or("BLACKWELL_Q4_ROUTES","") == "1";
    const bool replay_only = env_or("BLACKWELL_Q4_REPLAY_ONLY","") == "1";
    // Never let an experimental path supply its own control captures.
    if (async) {
        ASSERT_FALSE(numpy);
        ASSERT_TRUE(replay_only);
    }
    const auto slot_text = env_or("BLACKWELL_Q4_SLOTS","16");
    const auto depth_text = env_or("BLACKWELL_Q4_PROTECTION","0");
    ASSERT_TRUE(depth_text=="0" || depth_text=="1" || depth_text=="2");
    const auto depth = unsigned(depth_text.front()-'0');
    ASSERT_TRUE(!slot_text.empty() && slot_text.find_first_not_of("0123456789")==std::string::npos);
    const size_t slots = env_or("BLACKWELL_Q4_ONE_SLOT","")=="1" ? 1 : std::stoull(slot_text);
    if (!async) {
        ASSERT_EQ(depth,0u);
        if (routes) { ASSERT_EQ(slots,16u); }
    }
    std::cout << "async=" << async << " depth=" << depth << " replay=" << replay_only << std::endl;
    std::cout << "policy=" << policy << " requested_slots=" << slots << std::endl;
    const auto plan = plan_prefix({1,2048,records,slots,Nvfp4Record::packed,
        Nvfp4Record::scales+Nvfp4Record::scalars,dense_limit,DecoderState::bytes(context),
        0,64*2048,1032*mib,2048*mib+96*mib+cache_bytes,host_budget(),free_device()},async);
    ASSERT_EQ(plan.slots,slots);
    const auto start = std::chrono::steady_clock::now();
    Weights weights(root);
    ASSERT_GE(host_budget(), bank + cache_bytes + 96*mib);
    NgramReader reader;
    reader.configure(weights.parts, mode, cache_bytes);
    ASSERT_GE(host_budget(), bank + 96*mib);
    using Cache = blackwell::moe::ExpertCache;
    Cache::Preload source{records,256,Nvfp4Record::raw,bank,
        [&](size_t i, std::span<uint8_t> dst) { weights.preload(i,dst); }};
    Cache::MigrationConfig config{depth,slots*Nvfp4Record::stride};
    auto owner = async ? std::make_unique<ExclusiveExperts>(source,slots,config)
                       : std::make_unique<ExclusiveExperts>(source,slots);
    auto& experts = *owner;
    ASSERT_EQ(experts.device_bytes(),slots*Nvfp4Record::stride);
    DecoderSession session(context,numpy);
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
    if (routes) {
        ASSERT_FALSE(numpy);
        // Teacher-forced text, code and multilingual continuations encoded by
        // tokenizer-compat/tokenizer.json. Cold cache per sequence.
        const std::vector<std::vector<uint32_t>> prompts{
            {760,6511,314,9338,369,11751,13,561,6511,314,9564,369,19241,13,561,6511,314,14898,369,21047,13},
            {727,51184,1393,1590,198,262,413,307,2564,220,16,25,198,285,460,220,16,198,262,460,307,348,51184,1393,471,220,16,8},
            {48,16451,19,11,195139,0,198,109266,6115,178007,170220,30,178499,11,3847,36691,10840,30}};
        const bool verify = replay_only;
        if (async) {
            // Validate actual transferred records, padding and a split-shard
            // expert. The one-slot case forces repeated D2H recovery.
            PinnedHostPool stage(Nvfp4Record::stride);
            std::vector<uint8_t> expected(Nvfp4Record::stride);
            const std::array<int,4> sample{0,48,127,255};
            const std::array<float,4> mass{.25f,.25f,.25f,.25f};
            for (int l : {33,0,39,33}) {
                experts.begin_token(1);
                experts.dispatch(l,sample,mass,[&](int id,float,const uint8_t* src) {
                    CUDA_CHECK_THROW(cudaMemcpyAsync(stage.base(),src,expected.size(),
                                                     cudaMemcpyDeviceToHost,experts.stream()));
                    weights.preload(l*256+id,{expected.data(),Nvfp4Record::raw});
                    CUDA_CHECK_THROW(cudaStreamSynchronize(experts.stream()));
                    if (std::memcmp(expected.data(),stage.base(),expected.size()))
                        throw std::runtime_error("Mismatched migrated payload");
                });
            }
            std::cout << "16 real record transfers checked" << std::endl;
        }
        const auto stem = directory.parent_path() / "q4-routes";
        std::ofstream csv(stem.string()+(verify ? "-replay.csv" : ".csv"));
        csv << "sequence,generation,layer,rank,expert,score,hit";
        if (async) csv << ",victim_plus_one";
        csv << '\n' << std::setprecision(9);
        std::fstream payload(stem.string()+".bin",std::ios::binary |
            (verify ? std::ios::in : (std::ios::out|std::ios::trunc)));
        ASSERT_TRUE(payload);
        for (size_t seq = 0; seq < prompts.size(); ++seq) {
            session.reset();
            experts.cancel();
            const auto before = experts.stats();
            size_t hits = 0;
            for (size_t g = 0; g < prompts[seq].size(); ++g) {
                std::array<int,8> chosen{};
                std::array<float,8> scores{};
                std::array<bool,8> resident{};
                const Trace record = [&](int layer, const char* name, const void* ptr, size_t bytes) {
                    const std::string_view key(name);
                    if (key!="ids" && key!="scores" && key!="index_ids" &&
                        key!="output" && key!="hidden" && key!="logits") return;
                    std::vector<char> data(bytes);
                    CUDA_CHECK_THROW(cudaMemcpy(data.data(),ptr,bytes,cudaMemcpyDeviceToHost));
                    if (verify) {
                        std::vector<char> original(bytes);
                        if (!payload.read(original.data(),bytes) || data != original)
                            throw std::runtime_error("Replay mismatch "+std::to_string(g)+"/"+
                                                     std::to_string(layer)+"/"+name);
                    } else if (!payload.write(data.data(),bytes)) throw std::runtime_error("Route capture");
                    if (key=="ids") std::memcpy(chosen.data(),data.data(),sizeof(chosen));
                    if (key=="scores") {
                        std::memcpy(scores.data(),data.data(),sizeof(scores));
                        if (!async)
                            for (size_t r = 0; r < chosen.size(); ++r)
                                resident[r] = experts.on_device(layer,chosen[r]);
                    }
                    if (key!="output") return;
                    std::array<int,8> ranks{0,1,2,3,4,5,6,7};
                    std::sort(ranks.begin(),ranks.end(),[&](int a,int b){return chosen[a]<chosen[b];});
                    size_t ordinal = 0;
                    const auto batch = experts.stats();
                    for (int r : ranks) {
                        // Synchronous trace is restricted to 16 slots. Even
                        // after a full row, 39 other layers separate uses.
                        const bool hit = async ? (batch.last_hit_mask & (1ull << ordinal)) != 0 : resident[r];
                        hits += hit;
                        csv << seq << ',' << g << ',' << layer << ',' << r << ',' << chosen[r]
                            << ',' << scores[r] << ',' << int(hit);
                        if (async) csv << ',' << batch.last_victim_plus_one[ordinal];
                        csv << '\n';
                        ++ordinal;
                    }
                };
                run(std::span<const uint32_t>(prompts[seq]).subspan(g,1),record);
                ASSERT_EQ(session.position(),g+1);
            }
            const auto after = experts.stats();
            std::cout << "sequence=" << seq << " steps=" << session.position()
                      << " hits=" << after.hits-before.hits << " misses=" << after.misses-before.misses
                      << " evictions=" << after.evictions-before.evictions
                      << " upload=" << after.upload_bytes-before.upload_bytes
                      << " download=" << after.download_bytes-before.download_bytes
                      << " protected=" << after.soft_evictions-before.soft_evictions << std::endl;
            if (async) {
                EXPECT_EQ(after.batches-before.batches,40*session.position());
            }
            EXPECT_EQ(after.upload_bytes-before.upload_bytes,(after.misses-before.misses)*Nvfp4Record::stride);
            EXPECT_EQ(after.download_bytes-before.download_bytes,(after.evictions-before.evictions)*Nvfp4Record::stride);
            EXPECT_EQ(after.device_experts+after.host_experts,records);
            EXPECT_EQ(hits,after.hits-before.hits);
            EXPECT_EQ(after.hits-before.hits+after.misses-before.misses,320*session.position());
        }
        if (verify) EXPECT_EQ(payload.peek(),std::char_traits<char>::eof());
        else ASSERT_TRUE(payload.flush());
        ASSERT_TRUE(csv.flush());
        return;
    }
    if (env_or("BLACKWELL_Q4_BASELINE", "") == "1") {
        // Keep trace I/O and numerical comparisons out of the measured ranges.
        // Match every timed row against the existing verified capture afterward.
        using Clock = std::chrono::steady_clock;
        const Trace ranges = [](int layer, const char* op, const void*, size_t) {
            const std::string_view name(op);
            if (name == "input") {
                nvtxRangePushA(("q4-L" + std::to_string(layer)).c_str());
                if (layer == 1) nvtxRangePushA("q4-ple");
            } else if (name == "scores") nvtxRangePushA("q4-ffn");
            else if (name == "output" || name == "routed" || name == "ple") {
                nvtxRangePop();
                if (layer == 39 && name == "output") nvtxRangePushA("q4-head");
            } else if (name == "logits") nvtxRangePop();
        };
        for (int repeat = 0; repeat < 4; ++repeat) {
            session.reset();
            for (size_t t = 0; t < ids.size(); ++t) {
                const auto before = experts.stats();
                const auto io = reader.stats();
                const auto label = t == 0 ? "q4-prefill" : t == 3 ? "q4-decode" : "q4-context";
                nvtxRangePushA(label);
                const auto begin = Clock::now();
                const float* result = run(tokens.subspan(t,1), ranges);
                const double ms = std::chrono::duration<double,std::milli>(Clock::now()-begin).count();
                nvtxRangePop();
                const auto after = experts.stats();
                const auto reads = reader.stats();
                PROCESS_MEMORY_COUNTERS memory{};
                ASSERT_TRUE(K32GetProcessMemoryInfo(GetCurrentProcess(), &memory, sizeof(memory)));
                std::cout << label << " repeat=" << repeat << " t=" << t << " ms=" << ms
                          << " hits=" << after.hits-before.hits << " misses=" << after.misses-before.misses
                          << " evictions=" << after.evictions-before.evictions
                          << " ple_bytes=" << reads.source_bytes-io.source_bytes
                          << " ple_hits=" << reads.hits-io.hits << " free_device=" << free_device()
                          << " peak_ws=" << memory.PeakWorkingSetSize << std::endl;
                std::vector<float> logits(248320), expected(248320);
                const auto path = directory / (std::to_string(t)+"_40_logits.bin");
                ASSERT_TRUE(std::ifstream(path,std::ios::binary).read(
                    reinterpret_cast<char*>(expected.data()),expected.size()*sizeof(float)));
                CUDA_CHECK_THROW(cudaMemcpy(logits.data(),result,logits.size()*sizeof(float),cudaMemcpyDeviceToHost));
                ASSERT_EQ(0, std::memcmp(logits.data(),expected.data(),logits.size()*sizeof(float)));
            }
        }
        return;
    }
    int pos = 0;
    // A replay-only pass requires all files from a previous successful run.
    bool replay = replay_only;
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
