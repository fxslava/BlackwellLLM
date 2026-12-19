#pragma once
namespace q4_stage {
using Json = nlohmann::json;
using Ids = std::vector<uint32_t>;
using Messages = std::vector<std::pair<std::string,std::string>>;
using Clock = std::chrono::steady_clock;

#include "q4_lifecycle_stage.h"

// The first case also records layer boundaries for independent diagnosis.
// No capture, host-memory probes or disk writes in timed generation.
void teacher(const Json& cases, const std::string& stem, DecoderSession& session,
             NgramReader& reader, Weights& weights, ExclusiveExperts& experts,
             const WeightLookup& lookup) {
    std::ofstream logits(stem+".f32",std::ios::binary);
    std::ofstream trace(stem+".trace",std::ios::binary);
    for (const auto& c : cases) {
        if (!c.contains("target")) continue;
        auto input=c.at("prompt").get<Ids>();
        ASSERT_FALSE(input.empty());
        const size_t first=input.size()-1;
        auto target=c.at("target").get<Ids>();
        ASSERT_FALSE(target.empty());
        input.insert(input.end(),target.begin(),target.end()-1);
        session.reset();
        experts.cancel();
        size_t row=0;
        session.run_prompt(input,reader,weights.hash,weights.scale,experts,lookup,
            [&](int,const char* op,const void* ptr,size_t bytes) {
                std::string_view key(op);
                bool scores=key=="logits";
                bool diagnostic=c.at("name")=="instruction" &&
                    (key=="router" || key=="ids" || key=="scores" || key=="index_ids" ||
                     key=="output" || key=="hidden" || scores);
                if (diagnostic || (scores && row>=first)) {
                    std::vector<char> data(bytes);
                    CUDA_CHECK_THROW(cudaMemcpy(data.data(),ptr,bytes,cudaMemcpyDeviceToHost));
                    if (diagnostic) trace.write(data.data(),bytes);
                    if (scores && row>=first) logits.write(data.data(),bytes);
                }
                if (scores) ++row;
            });
        ASSERT_EQ(row,input.size());
    }
    ASSERT_TRUE(logits.flush() && trace.flush());
    session.reset();
    experts.cancel();
}

void generate_cases(const std::string& root,const std::string& policy, HybridMode mode,
                    DecoderSession& session,NgramReader& reader,Weights& weights,
                    ExclusiveExperts& experts,const WeightLookup& lookup,double init_ms) {
    const bool native=session.arithmetic()==Arithmetic::bf16;
    const std::string stem=(native ? "out/bf16/generation-" : "out/generation-")+policy;
    std::ifstream file("out/generation.json");
    const auto plan=Json::parse(file);
    const auto& cases=plan.at("cases");
    Chat chat(root);
    for (const auto& c : cases) {
        auto messages=c.at("messages").get<Messages>();
        if (!messages.empty())
            EXPECT_EQ(chat.encode(messages),c.at("prompt").get<Ids>()) << c.at("name");
    }
    const auto& probe=plan.at("probe");
    EXPECT_EQ(chat.encode(probe.at("messages").get<Messages>()),probe.at("prompt").get<Ids>());
    Generation gen(session,reader,weights.hash,weights.scale,experts,lookup);
    if (env_or("BLACKWELL_Q4_LIFECYCLE_ONLY","")=="1") {
        ASSERT_EQ(mode,HybridMode::first);
        lifecycle(gen,experts,cases.at(0).at("prompt").get<Ids>());
        return;
    }
    Json report={{"policy",policy},{"arithmetic",native ? "bf16" : "ordered"},{"init_ms",init_ms},{"revision",plan.at("revision")},
                 {"pinned",experts.pinned_bytes()+session.pinned_bytes()}};
    for (int repeat=0;repeat<2;++repeat) {
        for (const auto& c : cases) {
            // Warm model and PLE, reset sequence and slots for every trial.
            if (repeat && c.at("name")!="p64") continue;
            const auto prompt=c.at("prompt").get<Ids>();
            const auto limit=c.at("limit").get<size_t>();
            gen.reset();

            const auto before=experts.stats();
            size_t cpu=0,rows=0;
            double work=0,wait=0,issue=0;
            Ids emitted;
            std::vector<double> times;
            emitted.reserve(limit);
            times.reserve(limit);
            const auto begin=Clock::now();
            auto elapsed=[&]{return std::chrono::duration<double,std::milli>(Clock::now()-begin).count();};
            double prefill=0;
            const auto result=gen.generate(prompt,limit,[&](uint32_t token) {
                emitted.push_back(token);
                times.push_back(elapsed());
            },{},[&](int,const char* op,const void*,size_t) {
                const std::string_view key(op);
                if (key=="logits" && ++rows==prompt.size()) {
                    CUDA_CHECK_THROW(cudaStreamSynchronize(nullptr));
                    prefill=elapsed();
                }
                if (key=="output" && experts.hybrid()) {
                    const auto& r=experts.last_row();
                    cpu+=r.plan.cpu;
                    work+=r.cpu_work_us;
                    wait+=r.input_wait_us;
                    issue+=r.return_issue_us;
                }
            },mode,mode);
            const auto wall=elapsed();
            auto after=experts.stats();
            ASSERT_EQ(emitted,result.tokens);
            ASSERT_EQ(rows,gen.position());
            ASSERT_EQ(rows,prompt.size()+emitted.size()+size_t(result.eos));
            ASSERT_LE(rows,384u);
            ASSERT_EQ(after.device_experts+after.host_experts,records);
            ASSERT_EQ(cpu+after.hits-before.hits+after.misses-before.misses,320*rows);
            ASSERT_EQ(after.upload_bytes-before.upload_bytes,(after.misses-before.misses)*Nvfp4Record::stride);
            ASSERT_EQ(after.download_bytes-before.download_bytes,(after.evictions-before.evictions)*Nvfp4Record::stride);
            std::string text;
            for (auto id:emitted) text+=chat.decode(id);
            PROCESS_MEMORY_COUNTERS memory{};
            ASSERT_TRUE(K32GetProcessMemoryInfo(GetCurrentProcess(), &memory, sizeof(memory)));
            const size_t available=free_device();
            ASSERT_GE(available,1536*mib);
            Json measurement={{"name",c.at("name")},{"repeat",repeat},{"prompt",prompt.size()},
                {"tokens",emitted},{"bytes",std::vector<uint8_t>(text.begin(),text.end())},{"eos",result.terminal},{"times",times},
                {"wall",wall},{"prefill",prefill},{"position",rows},{"cpu",cpu},
                {"hits",after.hits-before.hits},{"misses",after.misses-before.misses},
                {"upload",after.upload_bytes-before.upload_bytes},{"download",after.download_bytes-before.download_bytes},
                {"cpu_work_us",work},{"input_wait_us",wait},{"return_issue_us",issue},
                {"free",available},{"peak_ws",memory.PeakWorkingSetSize},{"commit",memory.PeakPagefileUsage}};
            std::cout << c.at("name") << " rows=" << rows << " ms=" << wall << std::endl;
            report["runs"].push_back(measurement);
            std::ofstream log(stem+".json");
            ASSERT_TRUE(log << report.dump(2) << std::endl);
        }
    }
    gen.reset();
    ASSERT_NO_FATAL_FAILURE(teacher(cases,stem,session,reader,weights,experts,lookup));
    if (mode==HybridMode::first) {
        ASSERT_NO_FATAL_FAILURE(lifecycle(gen,experts,cases.at(0).at("prompt").get<Ids>()));
    }
}
}
