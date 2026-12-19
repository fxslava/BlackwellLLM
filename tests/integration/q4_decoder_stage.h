#pragma once
#include <iomanip>
#include "q4_generation.h"
#include "q4_chat.h"

namespace {
namespace q4_stage {
constexpr size_t mib = 1u << 20;
constexpr size_t records = 40 * 256;
constexpr size_t bank = records * Nvfp4Record::stride;
constexpr size_t dense_limit = 5389 * mib;
const std::string language = "model.language_model.";
const std::string ngram = language + "layers.1.ple.ple_embedding.";

// Separate diagnostic only. Cost of a real MLP row and result-sized batches,
// with one explicit event completion per copy and no expert arithmetic.
struct TransferProbe {
    static constexpr size_t row = 2048*sizeof(float);
    PinnedHostPool host{8*row};
    blackwell::DeviceBuffer<float> device;
    struct Event {
        cudaEvent_t value{};
        Event() { CUDA_CHECK_THROW(cudaEventCreate(&value)); }
        ~Event() { cudaEventDestroy(value); }
    } start, end;
    std::ofstream csv{"out/q4-transfer.csv"};
    int repeat{}, position{};

    TransferProbe() {
        csv.exceptions(std::ios::badbit | std::ios::failbit);
        csv << "repeat,position,layer,copy,rows,event_us,host_us\n";
        device.allocate(8*row/sizeof(float));
    }

    void sample(int layer, const void* input, size_t bytes) {
        if (bytes != row) throw std::runtime_error("Expected one MLP row");
        auto copy = [&](void* dst, const void* src, cudaMemcpyKind kind, int rows) {
            using Clock = std::chrono::steady_clock;
            auto t = Clock::now();
            CUDA_CHECK_THROW(cudaEventRecord(start.value));
            CUDA_CHECK_THROW(cudaMemcpyAsync(dst,src,rows*row,kind));
            CUDA_CHECK_THROW(cudaEventRecord(end.value));
            CUDA_CHECK_THROW(cudaEventSynchronize(end.value));
            auto wall = std::chrono::duration<double,std::micro>(Clock::now()-t).count();
            float ms{};
            CUDA_CHECK_THROW(cudaEventElapsedTime(&ms,start.value,end.value));
            csv << repeat << ',' << position << ',' << layer << ','
                << (kind==cudaMemcpyDeviceToHost?"D2H":"H2D") << ','
                << rows << ',' << ms*1000 << ',' << wall << '\n';
        };
        copy(host.base(),input,cudaMemcpyDeviceToHost,1);
        for (int i=1;i<8;++i)
            std::memcpy(static_cast<char*>(host.base())+i*row,host.base(),row);
        for (int rows : {1,4,8}) copy(device.get(),host.base(),cudaMemcpyHostToDevice,rows);
    }
};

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

#include "q4_generation_stage.h"

TEST(Q4Stage, Decoder) {
    using namespace q4_stage;
    const auto root = env_or("BLACKWELL_Q4_MODEL", "");
    if (root.empty()) GTEST_SKIP() << "Opt-in Q4 decoder";
    const bool numpy = env_or("BLACKWELL_Q4_NUMPY", "") == "1";
    const auto bf16_flag = env_or("BLACKWELL_Q4_BF16", "0");
    ASSERT_TRUE(bf16_flag=="0" || bf16_flag=="1");
    const bool native=bf16_flag=="1";
    ASSERT_FALSE(native && numpy);
    if (numpy) { ASSERT_NE(env_or("BLACKWELL_Q4_BASELINE",""), "1"); }
    const auto directory = std::filesystem::current_path() / "out" /
                           (native ? "bf16" : numpy ? "q4-portable" : "q4-decoder");
    std::cout << "capture=" << directory << std::endl;
    std::filesystem::create_directories(directory);
    const bool generation=env_or("BLACKWELL_Q4_GENERATE","")=="1";
    const int context=generation ? int(Generation::limit) : 64;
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
    if (native) {
        ASSERT_TRUE(async && (generation || env_or("BLACKWELL_Q4_CONNECTED","0")=="1"));
        ASSERT_FALSE(routes);
        ASSERT_NE(env_or("BLACKWELL_Q4_BASELINE","0"), "1");
    }
    if (generation) {
        ASSERT_TRUE(async && !routes && !numpy && policy=="hybrid");
        ASSERT_EQ(env_or("BLACKWELL_Q4_CONNECTED","0"),"0");
        ASSERT_EQ(env_or("BLACKWELL_Q4_BASELINE","0"),"0");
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
    const auto path_mode = env_or("BLACKWELL_Q4_HYBRID",generation ? "first" : "gpu");
    ASSERT_TRUE(path_mode=="gpu" || (async && !routes && (path_mode=="first" ||
                path_mode=="fixed" || path_mode=="dynamic")));
    HybridConfig hybrid{path_mode=="first" ? HybridMode::first :
                        path_mode=="fixed" ? HybridMode::fixed :
                        path_mode=="dynamic" ? HybridMode::dynamic : HybridMode::gpu,
                        std::stoull(env_or("BLACKWELL_Q4_LIMIT",path_mode=="fixed"?"4":"8")),
                        std::stoull(env_or("BLACKWELL_Q4_TEAMS","4")),
                        std::stoull(env_or("BLACKWELL_Q4_THREADS","1"))};
    std::cout << "mode=" << path_mode << " limit=" << hybrid.limit << " teams=" << hybrid.teams
              << " workers=" << hybrid.threads << std::endl;
    auto owner = async ? std::make_unique<ExclusiveExperts>(source,slots,config,hybrid)
                       : std::make_unique<ExclusiveExperts>(source,slots);
    auto& experts = *owner;
    ASSERT_EQ(experts.device_bytes(),slots*Nvfp4Record::stride);
    const auto kv_name=env_or("QSA_KV","legacy");
    ASSERT_TRUE(kv_name=="legacy" || (generation && native &&
        (kv_name=="gpu" || kv_name=="ram" || kv_name=="gpu_int8" || kv_name=="ram_int8")));
    const auto kv_mode=kv_name=="gpu" ? KvMode::gpu : kv_name=="ram" ? KvMode::ram :
        kv_name=="gpu_int8" ? KvMode::gpu_int8 : kv_name=="ram_int8" ? KvMode::ram_int8 : KvMode::legacy;
    DecoderSession session(context, native ? Arithmetic::bf16 : numpy ? Arithmetic::numpy : Arithmetic::ordered,
                           kv_mode);
    const WeightLookup lookup = [&](const std::string& key) {
        const auto& w = weights.dense.at(key);
        return MixView<const Bf16>{w.get(),w.count()};
    };
    ASSERT_GE(free_device(), 1536*mib);
    std::cout << "init_ms=" << std::chrono::duration<double,std::milli>(
        std::chrono::steady_clock::now()-start).count() << " free_device=" << free_device()
        << " pinned=" << experts.pinned_bytes()+session.pinned_bytes() << std::endl;

    if (generation) {
        const auto init_ms=std::chrono::duration<double,std::milli>(
            std::chrono::steady_clock::now()-start).count();
        generate_cases(root,path_mode,hybrid.mode,session,reader,weights,experts,lookup,init_ms);
        return;
    }
    const std::array<uint32_t,4> ids{9707,11,1879,0};
    const std::span<const uint32_t> tokens(ids);
    auto run = [&](std::span<const uint32_t> chunk, const Trace& trace) {
        return session.run(chunk,reader,weights.hash,weights.scale,experts,lookup,trace);
    };
    const bool connected = env_or("BLACKWELL_Q4_CONNECTED","")=="1";
    if (routes || connected) {
        ASSERT_FALSE(numpy);
        // Teacher-forced text, code and multilingual continuations encoded by
        // tokenizer-compat/tokenizer.json. Cold cache per sequence.
        const std::vector<std::vector<uint32_t>> prompts{
            {760,6511,314,9338,369,11751,13,561,6511,314,9564,369,19241,13,561,6511,314,14898,369,21047,13},
            {727,51184,1393,1590,198,262,413,307,2564,220,16,25,198,285,460,220,16,198,262,460,307,348,51184,1393,471,220,16,8},
            {48,16451,19,11,195139,0,198,109266,6115,178007,170220,30,178499,11,3847,36691,10840,30}};
        if (connected) {
            ASSERT_TRUE(async && !routes);
            // New teacher-forced continuations, held out from model calibration.
            const std::vector<std::vector<uint32_t>> held{
                {5836,279,11456,47698,11,279,14367,11354,2526,22371,3162,279,2235,9506,13759,13},
                {727,31456,19490,1590,198,262,460,2542,3553,348,1857,364,1857,11,869,303,12867,19490,578},
                {2229,5257,16821,3656,52225,13,188853,172507,156975,171149,150438,68335,30}};
            using Clock = std::chrono::steady_clock;
            const auto stem = std::string(native ? "out/bf16/connected-" : "out/connected-")+path_mode+"-"+std::to_string(hybrid.teams);
            std::ofstream tokens_csv(stem+".csv"), layers(stem+"-layers.csv");
            tokens_csv << "repeat,seq,t,ms,cpu,hits,misses,upload,download,free_device,peak_ws,commit\n";
            layers << "repeat,seq,t,layer,host_us,cpu,mask,hot,lookup,assignment,input_wait,dispatch,"
                      "gpu_issue,cpu_wait,return_issue,status,cpu_span,cpu_work,prepare,cpu_late,gpu_late,"
                      "join50,join95,reason\n";
            // Touch runtime and PLE, then start each trial with empty expert slots.
            run(tokens.first(1),{});
            for (int repeat=0; repeat<3; ++repeat) {
                for (size_t seq=0; seq<held.size(); ++seq) {
                    session.reset();
                    experts.cancel();
                    for (size_t t=0; t<held[seq].size(); ++t) {
                        std::array<HybridRow,40> rows{};
                        std::array<double,40> wall{};
                        Clock::time_point layer_start;
                        const Trace measure = [&](int l,const char* op,const void*,size_t) {
                            if (std::string_view(op)=="input") layer_start=Clock::now();
                            if (std::string_view(op)=="output") {
                                wall.at(l)=std::chrono::duration<double,std::micro>(Clock::now()-layer_start).count();
                                if (experts.hybrid()) rows.at(l)=experts.last_row();
                            }
                        };
                        const auto before=experts.stats();
                        const auto begin=Clock::now();
                        const auto* logits=run(std::span(held[seq]).subspan(t,1),measure);
                        const auto ms=std::chrono::duration<double,std::milli>(Clock::now()-begin).count();
                        const auto after=experts.stats();
                        size_t cpu=0;
                        for (size_t l=0; l<40; ++l) {
                            const auto& r=rows[l];
                            cpu+=r.plan.cpu;
                            layers << repeat << ',' << seq << ',' << t << ',' << l << ',' << wall[l] << ','
                                   << r.plan.cpu << ',' << r.plan.cpu_mask << ',' << r.hot_mask << ','
                                   << r.lookup_us << ',' << r.assignment_us << ',' << r.input_wait_us << ','
                                   << r.dispatch_us << ',' << r.gpu_issue_us << ',' << r.cpu_wait_us << ','
                                   << r.return_issue_us << ',' << r.status_us << ',' << r.cpu_span_us << ','
                                   << r.cpu_work_us << ',' << r.prepare_us << ',' << r.cpu_late << ','
                                   << r.gpu_late << ',' << r.plan.p50.join_us << ',' << r.plan.p95.join_us
                                   << ',' << r.plan.reason << '\n';
                        }
                        ASSERT_NE(logits,nullptr);
                        ASSERT_EQ(session.position(),t+1);
                        ASSERT_EQ(cpu+after.hits-before.hits+after.misses-before.misses,320u);
                        ASSERT_EQ(after.device_experts+after.host_experts,records);
                        ASSERT_EQ(after.upload_bytes-before.upload_bytes,(after.misses-before.misses)*Nvfp4Record::stride);
                        ASSERT_EQ(after.download_bytes-before.download_bytes,(after.evictions-before.evictions)*Nvfp4Record::stride);
                        PROCESS_MEMORY_COUNTERS memory{};
                        ASSERT_TRUE(K32GetProcessMemoryInfo(GetCurrentProcess(), &memory, sizeof(memory)));
                        tokens_csv << repeat << ',' << seq << ',' << t << ',' << ms << ',' << cpu << ','
                                   << after.hits-before.hits << ',' << after.misses-before.misses << ','
                                   << after.upload_bytes-before.upload_bytes << ',' << after.download_bytes-before.download_bytes
                                   << ',' << free_device() << ',' << memory.PeakWorkingSetSize << ','
                                   << memory.PeakPagefileUsage << '\n';
                    }
                }
            }
            ASSERT_TRUE(tokens_csv.flush() && layers.flush());

            // Separate replay, covering the historical corpus and the new trials.
            // Experimental paths can never create their own control.
            const bool verify=experts.hybrid();
            std::fstream ref(native ? "out/bf16/connected-reference.bin" : "out/connected-reference.bin",std::ios::binary |
                (verify ? std::ios::in : (std::ios::out|std::ios::trunc)));
            ASSERT_TRUE(ref);
            size_t changed=0, routes_changed=0, compared=0, failed=0;
            double worst=0, peak_error=0;
            for (const auto* corpus : {&prompts,&held}) {
                for (size_t seq=0; seq<corpus->size(); ++seq) {
                    session.reset();
                    experts.cancel();
                    const auto& prompt=(*corpus)[seq];
                    for (size_t t=0; t<prompt.size(); ++t) {
                        const Trace compare = [&](int l,const char* op,const void* ptr,size_t size) {
                            const std::string_view key(op);
                            if (key!="ids" && key!="scores" && key!="router" && key!="index_ids" &&
                                key!="routed" && key!="output" && key!="hidden" && key!="logits") return;
                            ++compared;
                            std::vector<float> data(size/4), expected(size/4);
                            CUDA_CHECK_THROW(cudaMemcpy(data.data(),ptr,size,cudaMemcpyDeviceToHost));
                            if (!verify) {
                                if (!ref.write(reinterpret_cast<char*>(data.data()),size))
                                    throw std::runtime_error("Control write");
                                return;
                            }
                            if (!ref.read(reinterpret_cast<char*>(expected.data()),size))
                                throw std::runtime_error("Missing connected reference");
                            const bool exact=!std::memcmp(data.data(),expected.data(),size);
                            if (!exact) ++changed;
                            bool bad=false;
                            if (key=="ids" || key=="index_ids") {
                                if (!exact) {
                                    if (!routes_changed++) std::cout << "first discrete change seq=" << seq
                                        << " t=" << t << " layer=" << l << " key=" << key << std::endl;
                                    bad=true;
                                }
                            } else {
                                double ss=0, err=0, peak=0, delta=0;
                                for (size_t i=0;i<data.size();++i) {
                                    const double x=expected[i], d=data[i]-x;
                                    if (!std::isfinite(x) || !std::isfinite(d)) bad=true;
                                    ss+=x*x; err+=d*d;
                                    peak=(std::max)(peak,std::abs(x));
                                    delta=(std::max)(delta,std::abs(d));
                                }
                                const double rel=ss ? std::sqrt(err/ss) : std::sqrt(err);
                                worst=(std::max)(worst,rel);
                                peak_error=(std::max)(peak_error,delta);
                                if (key=="scores" || key=="router") bad |= delta>(key=="scores"?2e-6:2e-5);
                                else bad |= ss ? (rel>=1e-5 || delta>=2e-5*peak+1e-6) : err!=0;
                            }
                            if (bad && !failed++) std::cout << "first failure held=" << (corpus==&held)
                                << " seq=" << seq << " t=" << t << " layer=" << l << " key=" << key << std::endl;
                        };
                        run(std::span(prompt).subspan(t,1),compare);
                    }
                }
            }
            if (verify) EXPECT_EQ(ref.peek(),std::char_traits<char>::eof());
            else ASSERT_TRUE(ref.flush());
            std::cout << "compared=" << compared << " changed=" << changed << " failed=" << failed
                      << " routes_changed=" << routes_changed << " worst_rel=" << worst
                      << " worst_abs=" << peak_error << std::endl;
            EXPECT_EQ(failed,0u);
            return;
        }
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
        const auto probe = env_or("BLACKWELL_Q4_TRANSFER_PROBE","")=="1"
            ? std::make_unique<TransferProbe>() : nullptr;
        const Trace ranges = [&](int layer, const char* op, const void* ptr, size_t bytes) {
            const std::string_view name(op);
            if (probe && name == "mlp_input") probe->sample(layer,ptr,bytes);
            if (name == "input") {
                nvtxRangePushA(("q4-L" + std::to_string(layer)).c_str());
                if (layer == 1) nvtxRangePushA("q4-ple");
            } else if (name == "scores") nvtxRangePushA("q4-ffn");
            else if (name == "output" || name == "routed" || name == "ple") {
                if (name=="routed" && experts.hybrid())
                    nvtxMarkA(("cpu="+std::to_string(experts.last_row().plan.cpu)).c_str());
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
                if (probe) {
                    probe->repeat = repeat;
                    probe->position = int(t);
                }
                nvtxRangePushA(label);
                const auto begin = Clock::now();
                const float* result = run(tokens.subspan(t,1), ranges);
                const double ms = std::chrono::duration<double,std::milli>(Clock::now()-begin).count();
                nvtxRangePop();
                const auto after = experts.stats();
                const auto reads = reader.stats();
                PROCESS_MEMORY_COUNTERS memory{};
                ASSERT_TRUE(K32GetProcessMemoryInfo(GetCurrentProcess(), &memory, sizeof(memory)));
                std::cout << (probe ? "probe-only " : "") << label << " repeat=" << repeat << " t=" << t << " ms=" << ms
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
