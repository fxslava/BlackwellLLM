// Included by the existing layer-3 oracle. Reuse its real projected inputs and device IDs.
namespace pagekv = blackwell::kv;

struct PagedProbe {
    static constexpr int C = 2055, R = 16, P = (C+R-1)/R;
    CudaVector<float> k{C*512}, v{C*512}, gate{4096}, reference{4096}, result{4096};
    CudaVector<float> reconstructed_k{C*512}, reconstructed_v{C*512};
    CudaVector<Bf16> payload{C*1024};
    CudaVector<pagekv::Int8Row> packed{C};
    CudaVector<pagekv::PageView> table{P};
    CudaVector<int> invalid{1};

    PagedProbe(std::vector<float> keys, std::vector<float> values) {
        std::vector<Bf16> rows(C*1024);
        for (int i=0; i<C*512; ++i) {
            const int j = (i/512)*1024+i%512;
            rows[j] = __float2bfloat16(keys[i]);
            rows[j+512] = __float2bfloat16(values[i]);
            keys[i] = __bfloat162float(rows[j]);
            values[i] = __bfloat162float(rows[j+512]);
        }
        payload.upload(rows);
        k.upload(keys);
        v.upload(values);
        // Independent scalar oracle for all sealed rows. Tail remains original.
        for (auto* plane : {&keys, &values}) {
            for (int first=0; first<C/R*R*512; first+=256) {
                float peak=0.f;
                for (int j=0;j<256;++j) peak=(std::max)(peak,std::abs((*plane)[first+j]));
                const float scale=peak==0.f ? 1.f : peak/127.f;
                for (int j=0;j<256;++j) {
                    float& x=(*plane)[first+j];
                    x=__bfloat162float(__float2bfloat16(std::clamp(std::nearbyint(x/scale),-127.f,127.f)*scale));
                }
            }
        }
        reconstructed_k.upload(keys);
        reconstructed_v.upload(values);
        gate.upload(std::vector<float>(4096, 0.5f));
        invalid.upload(std::vector<int>{0});
    }

    PagedAttention setup(SelectedAttention& control, bool compressed=false) {
        control.k = {k.d_ptr,C*512};
        control.v = {v.d_ptr,C*512};
        control.output = {reference.d_ptr,4096};
        std::vector<pagekv::PageView> views(P);
        const int end = control.start+1;
        for (int t=0; t<end; t+=R) {
            views[t/R] = compressed && t+R<=end ?
                pagekv::PageView{packed.d_ptr+t, R, pagekv::Format::int8} :
                pagekv::PageView{payload.d_ptr+t*1024, (std::min)(R,end-t), pagekv::Format::bf16};
        }
        table.upload(views);
        return {control.start,1,C,R,{table.d_ptr,size_t((end+R-1)/R)},control.q,control.ids,
                {gate.d_ptr,4096},{result.d_ptr,4096},pagekv::Phase::decode,{invalid.d_ptr,1}};
    }

    void verify(SelectedAttention control) {
        const auto op = setup(control);
        ASSERT_EQ(launch_selected_attention(control,nullptr,op.gate),cudaSuccess);
        ASSERT_EQ(launch_paged_attention(op,nullptr),cudaSuccess);
        std::vector<float> a,b;
        std::vector<int> status;
        reference.download(a);
        result.download(b);
        invalid.download(status);
        ASSERT_EQ(status[0],0);
        ASSERT_EQ(std::memcmp(a.data(),b.data(),4096*sizeof(float)),0);
        if (control.start+1 != C) return;
        ASSERT_EQ(pagekv::launch_pack_int8(payload.d_ptr,packed.d_ptr,C/R*R,invalid.d_ptr,nullptr),cudaSuccess);
        invalid.download(status);
        ASSERT_EQ(status[0],0);
        const auto mixed=setup(control,true);
        control.k={reconstructed_k.d_ptr,C*512};
        control.v={reconstructed_v.d_ptr,C*512};
        ASSERT_EQ(launch_selected_attention(control,nullptr,mixed.gate),cudaSuccess);
        ASSERT_EQ(launch_paged_attention(mixed,nullptr),cudaSuccess);
        reference.download(a);
        result.download(b);
        invalid.download(status);
        ASSERT_EQ(status[0],0);
        ASSERT_EQ(std::memcmp(a.data(),b.data(),4096*sizeof(float)),0) << "mixed sparse decode";
    }

    template<class F>
    void measure(const char* label, F launch) {
        using Clock=std::chrono::steady_clock;
        constexpr int N=100;
        for (int i=0;i<10;++i) ASSERT_EQ(launch(),cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(nullptr),cudaSuccess);
        struct Samples {
            std::array<cudaEvent_t,N+1> events{};
            ~Samples() { for (auto e : events) if (e) cudaEventDestroy(e); }
        } samples;
        auto& events=samples.events;
        for (auto& event : events) ASSERT_EQ(cudaEventCreate(&event),cudaSuccess);
        // Keep host timing free of the per-launch events used for percentiles.
        ASSERT_EQ(cudaEventRecord(events.front()),cudaSuccess);
        const auto before=Clock::now();
        for (int i=0;i<N;++i) ASSERT_EQ(launch(),cudaSuccess);
        const auto host=std::chrono::duration<double,std::micro>(Clock::now()-before).count()/N;
        ASSERT_EQ(cudaEventRecord(events.back()),cudaSuccess);
        ASSERT_EQ(cudaEventSynchronize(events.back()),cudaSuccess);
        float ms=0;
        ASSERT_EQ(cudaEventElapsedTime(&ms,events.front(),events.back()),cudaSuccess);
        ASSERT_EQ(cudaEventRecord(events[0]),cudaSuccess);
        for (int i=0;i<N;++i) {
            ASSERT_EQ(launch(),cudaSuccess);
            ASSERT_EQ(cudaEventRecord(events[i+1]),cudaSuccess);
        }
        ASSERT_EQ(cudaEventSynchronize(events.back()),cudaSuccess);
        std::array<float,N> times{};
        for (int i=0;i<N;++i) ASSERT_EQ(cudaEventElapsedTime(&times[i],events[i],events[i+1]),cudaSuccess);
        std::sort(times.begin(),times.end());
        std::cout << "T=" << C << " " << label << " stream_us=" << ms*1000/N
                  << " host_enqueue_us=" << host << " p50_us=" << times[49]*1000
                  << " p95_us=" << times[94]*1000 << "\n";
    }

    void benchmark(SelectedAttention control, Indexer op) {
        // Last append is one unfinished tail row, so repeated writes are idempotent.
        ASSERT_EQ(op.tokens,1);
        int device=0, threads=0;
        ASSERT_EQ(cudaGetDevice(&device),cudaSuccess);
        ASSERT_EQ(cudaDeviceGetAttribute(&threads,cudaDevAttrMaxThreadsPerMultiProcessor,device),cudaSuccess);
        for (auto phase : {pagekv::Phase::prefill,pagekv::Phase::decode}) {
            int blocks=0;
            ASSERT_EQ(paged_active_blocks(phase,&blocks),cudaSuccess);
            ASSERT_GT(blocks,0);
            std::cout << (phase==pagekv::Phase::prefill ? "prefill" : "decode")
                      << " theoretical_occupancy=" << blocks*256.0/threads << "\n";
        }
        auto paged=setup(control);
        measure("indexer", [&]{return launch_indexer(op,nullptr);});
        measure("native", [&]{return launch_selected_attention(control,nullptr,paged.gate);});
        measure("paged", [&]{return launch_paged_attention(paged,nullptr);});
        std::vector<int> status;
        invalid.download(status);
        ASSERT_EQ(status[0],0);
        measure("pack16", [&]{return pagekv::launch_pack_int8(payload.d_ptr,packed.d_ptr,R,invalid.d_ptr,nullptr);});
        ASSERT_EQ(pagekv::launch_pack_int8(payload.d_ptr,packed.d_ptr,C/R*R,invalid.d_ptr,nullptr),cudaSuccess);
        invalid.download(status);
        ASSERT_EQ(status[0],0);
        paged=setup(control,true);
        measure("mixed", [&]{return launch_paged_attention(paged,nullptr);});
        invalid.download(status);
        ASSERT_EQ(status[0],0);
    }
};
