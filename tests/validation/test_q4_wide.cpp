#ifdef BLACKWELL_Q4_DRAFTS
#include "common/cuda_test_utils.h"
#include "core/q4_generation.h"
#include "common/moe_fixture.h"
#include <cmath>
#include <limits>
#include <cstring>

namespace {
using namespace blackwell::qwen4;
using Q4WideCuda = test_utils::CudaStreamTest;

TEST(Q4WideCpu, WideOptInDoesNotChangeAdmission) {
    EXPECT_EQ(Generation::limit,1048576u);
    EXPECT_NO_THROW(Generation::admit(4096,0,384,1));
    EXPECT_THROW(Generation::admit(4096,0,4096,1),std::out_of_range);
    const auto validate=[](size_t rows,KvMode mode=KvMode::gpu,
                           QsaPath path=QsaPath::pointer,Arithmetic math=Arithmetic::bf16) {
        return DecoderSession::validate(4096,math,mode,rows,true,path);
    };
    for(size_t n : {8,32,64,128,256,512,1024}) EXPECT_EQ(validate(n),4096);
    EXPECT_THROW(validate(0),std::invalid_argument);
    EXPECT_THROW(validate(1025),std::invalid_argument);
    EXPECT_THROW(validate(128,KvMode::gpu,QsaPath::normal),std::invalid_argument);
    EXPECT_THROW(validate(128,KvMode::gpu,QsaPath::pointer,Arithmetic::numpy),std::invalid_argument);
    EXPECT_EQ(validate(128,KvMode::ram),4096);
    for(auto mode : {KvMode::legacy,KvMode::gpu_int8,KvMode::ram_int8})
        EXPECT_THROW(validate(128,mode),std::invalid_argument);
}

TEST_F(Q4WideCuda, PinnedRoutePreservesEveryGenerationAndBudget) {
    using Cache = blackwell::moe::ExpertCache;
    using Record = Nvfp4Record;
    using Row = ExclusiveExperts::Route;
    Cache::Preload source{8,8,Record::raw,8*Record::stride,
        [](size_t id,std::span<uint8_t> record) {
            test_utils::fill_cpu_expert(record,id%2==0);
        }};
    Cache::MigrationConfig cfg{};
    cfg.replicate = cfg.early_demand = cfg.async_route = true;
    EXPECT_THROW(ExclusiveExperts(source,8,cfg),std::invalid_argument);
    cfg.group_decode = true;
    CudaVector<int> dev(16);
    for (bool pinned : {false,true}) {
        cfg.early_shared = cfg.async_route = pinned;
        ExclusiveExperts experts(source,8,cfg);
        EXPECT_EQ(experts.pinned_bytes(),
                  2*Cache::kBatch*Record::stride + ExclusiveExperts::auxiliary_pinned(false,pinned));
        for (int generation = 0; generation < 16; ++generation) {
            Row input{}, actual{};
            for (int i = 0; i < 8; ++i) {
                input.ids[i]=(generation+i)%8;
                input.scores[i]=i==(generation%8) ? .5625f : .0625f;
            }
            ASSERT_EQ(cudaSuccess,cudaMemcpy(dev.d_ptr,&input,sizeof(input),cudaMemcpyHostToDevice));
            int issued = 0;
            experts.read_route(actual,dev.d_ptr,[&] {
                ++issued;
                EXPECT_EQ(cudaSuccess,cudaMemsetAsync(dev.d_ptr,0,sizeof(input)));
            });
            EXPECT_EQ(issued,int(pinned));
            EXPECT_EQ(0,std::memcmp(&actual,&input,sizeof(input)));
            experts.validate_route(actual.ids,actual.scores);
        }
    }
}

TEST_F(Q4WideCuda, MirroredRouterPublishesEveryRankIncludingInvalidRows) {
    using namespace decoder_detail;
    using namespace blackwell::moe;
    using Row = ExclusiveExperts::Route;
    PinnedHostPool pinned(sizeof(Row));
    void* device = nullptr;
    ASSERT_EQ(cudaSuccess,cudaHostGetDevicePointer(&device,pinned.base(),0));
    CudaVector<float> logits(256), scores(8);
    CudaVector<int> ids(8);
    NativeGraphs table(18,nullptr,logits.d_ptr,static_cast<int*>(device));
    const auto issue = [&](cudaStream_t s) {
        check(launch_mapped_top8(logits,ids,scores,table.mirror(),s));
    };
    table.run(Region::router,0,issue);
    table.upload();
    for (unsigned seed : {1u,2u,0u,3u}) {
        auto input = test_utils::random_uniform(256,seed,-8.f,8.f);
        if (!seed) input[18] = std::numeric_limits<float>::infinity();
        logits.upload(input);
        Row ref{}, actual{};
        ASSERT_EQ(cudaSuccess,launch_router_topk(logits,ids,scores,1,256,8));
        ASSERT_EQ(cudaSuccess,cudaMemcpy(ref.ids.data(),ids.d_ptr,8*sizeof(int),cudaMemcpyDeviceToHost));
        ASSERT_EQ(cudaSuccess,cudaMemcpy(ref.scores.data(),scores.d_ptr,8*sizeof(float),cudaMemcpyDeviceToHost));
        test_utils::poison(ids);
        test_utils::poison(scores);
        std::memset(pinned.base(),0x55,sizeof(Row));
        table.run(Region::router,0,issue);
        ASSERT_EQ(cudaSuccess,cudaStreamSynchronize(nullptr));
        ASSERT_EQ(std::memcmp(&ref,pinned.base(),sizeof(Row)),0);
        ASSERT_EQ(cudaSuccess,cudaMemcpy(actual.ids.data(),ids.d_ptr,8*sizeof(int),cudaMemcpyDeviceToHost));
        ASSERT_EQ(cudaSuccess,cudaMemcpy(actual.scores.data(),scores.d_ptr,8*sizeof(float),cudaMemcpyDeviceToHost));
        ASSERT_EQ(std::memcmp(&ref,&actual,sizeof(Row)),0);
    }
}

TEST_F(Q4WideCuda, NativeGraphsUnwindCaptureAndRejectStaleState) {
    using namespace decoder_detail;
    CudaVector<float> planes(3);
    NativeGraphs table(1,nullptr,planes.d_ptr);
    const auto emit = [&](cudaStream_t s) {
        check(cudaMemsetAsync(planes.d_ptr,0,sizeof(float),s));
    };
    EXPECT_THROW(table.run(Region::front,0,[&](cudaStream_t s) {
        emit(s);
        throw std::runtime_error("injected capture failure");
    }),std::runtime_error);
    table.run(Region::front,0,emit);
    table.select(planes.d_ptr+1);
    table.run(Region::front,0,emit);
    table.upload();
    EXPECT_THROW(table.upload(),std::logic_error);
    EXPECT_THROW(table.select(planes.d_ptr+2),std::logic_error);
    EXPECT_THROW(table.run(Region::head,39,emit),std::logic_error);
    for (int i=0; i<4; ++i) {
        table.select(planes.d_ptr+i%2);
        table.run(Region::front,0,[](cudaStream_t) { FAIL() << "recapture"; });
    }
    ASSERT_EQ(cudaSuccess,cudaStreamSynchronize(nullptr));
}

TEST_F(Q4WideCuda, SingleRowPreclearedStatusMatchesResetAndRetainsFailures) {
    using Step = decoder_detail::Step;
    using Cache = blackwell::moe::ExpertCache;
    using Record = Nvfp4Record;
    DecoderState state(4);
    CudaVector<float> x(Step::H), result(Step::H), scratch(2*1024*1024);
    std::vector<float> input(Step::H);
    input[0] = 6;
    x.upload(input);
    // Zero router weights produce a tie, resolved to expert IDs 0..7.
    CudaVector<__nv_bfloat16> zeros(Step::I*Step::H);
    WeightLookup lookup = [&](const std::string& name) -> Step::Weight {
        if (name == "mlp.gate.weight") return {zeros.d_ptr,256*Step::H};
        if (name == "mlp.shared_expert_gate.weight") return {zeros.d_ptr,Step::H};
        return {zeros.d_ptr,zeros.num_elements};
    };
    Trace trace;
    std::string key;
    Step step{lookup,trace,state,0,false,true,{},0,key};
    std::vector<float> reference;
    for (bool early : {false,true}) for (bool precleared : {false,true}) for (int mode : {0,1,2,3,4,5,6,7,8}) {
        if (mode && !early) continue;
        Cache::MigrationConfig cfg{};
        cfg.group_decode = mode!=0;
        cfg.native_experts = mode>=7;
        cfg.split_decode = mode==2 || mode==3 || mode==5 || cfg.native_experts;
        cfg.defer_status = mode>=3 && mode!=6;
        cfg.mapped_status = mode>=5;
        cfg.early_shared = cfg.defer_status && precleared && mode!=8;
        cfg.query_demand = cfg.defer_status;
        cfg.async_route = mode!=0 && (precleared || mode==8);
        cfg.skip_merge_clear = mode!=0 && precleared;
        cfg.replicate = true;
        cfg.early_demand = early;
        cfg.precleared = precleared;
        for (size_t bad : {0u,7u,8u}) {
            // Two layers keep layer zero nonterminal for deferred status.
            const size_t records = cfg.defer_status ? 16 : 8;
            Cache::Preload source{records,8,Record::raw,records*Record::stride,
                [bad](size_t id,std::span<uint8_t> record) {
                    test_utils::fill_cpu_expert(record,id%2==0);
                    if (id == bad) {
                        // First rank's invalid block must survive seven good
                        // ranks. Last rank's invalid down scale hits flag 55.
                        if (id == 0) record[Record::block_offset(1)] = 127;
                        else record[Record::block_offset(0)] = 0;
                    }
                }};
            ExclusiveExperts experts(source,8,cfg);
            // Capture the router and shared chain once. Exercise their replay
            // alongside both immutable expert phases, including after cancel.
            std::unique_ptr<decoder_detail::NativeGraphs> native;
            step.graphs = nullptr;
            if (cfg.native_experts) {
                native = std::make_unique<decoder_detail::NativeGraphs>(6,nullptr,state.recurrent(0),
                    mode==8 ? experts.route_mirror() : nullptr);
                step.graphs = native.get();
                step.ffn(x.d_ptr,result.d_ptr,experts,{{scratch.d_ptr,scratch.num_elements}});
                native->upload();
            }
            for (int pass=0; pass<2; ++pass) {
                if (cfg.split_decode && !experts.on_device(0,0)) {
                    // Seed even ranks. A bad ID 0 tests the early sticky
                    // flag surviving phase two, and ID 7 tests the tail.
                    constexpr std::array<int,4> evens{0,2,4,6};
                    constexpr std::array<float,4> weights{.25f,.25f,.25f,.25f};
                    experts.begin_token(1);
                    experts.dispatch(0,evens,weights,[](int,float,const uint8_t*) {});
                }
                ASSERT_EQ(cudaSuccess,cudaMemsetAsync(scratch.d_ptr,0xff,scratch.num_elements*sizeof(float)));
                experts.begin_token(1);
                const auto run = [&] {
                    step.ffn(x.d_ptr,result.d_ptr,experts,{{scratch.d_ptr,scratch.num_elements}});
                    if (!cfg.defer_status) return;
                    EXPECT_THROW((void)experts.free_slots(),std::logic_error);
                    if (bad < 8) {
                        // Enter another route with no diagnostic callback.
                        // It must reject the previous GPU status before any
                        // new lease is granted, even on a mixed hit batch.
                        step.ffn(x.d_ptr,result.d_ptr,experts,{{scratch.d_ptr,scratch.num_elements}});
                    } else {
                        experts.finish_pending({});
                    }
                };
                if (bad < 8) {
                    try {
                        run();
                        FAIL() << "invalid expert escaped status verification";
                    } catch (const std::runtime_error& error) {
                        ASSERT_STREQ(error.what(),cfg.defer_status ?
                                     "Invalid deferred expert batch" : "Invalid Q4 expert batch");
                    }
                    experts.cancel();
                    EXPECT_EQ(experts.free_slots(),8u);
                } else {
                    ASSERT_NO_THROW(run());
                    if (cfg.split_decode) EXPECT_EQ(experts.stats().last_hit_mask,pass ? 0xffu : 0x55u);
                    std::vector<float> actual;
                    result.download(actual);
                    ASSERT_TRUE(std::isfinite(actual[0]));
                    ASSERT_NE(actual[0],0.f);
                    if (reference.empty()) reference = actual;
                    ASSERT_EQ(0,std::memcmp(reference.data(),actual.data(),actual.size()*sizeof(float)));
                }
            }
        }
    }
}

TEST_F(Q4WideCuda, StableGatherAndWeightedScatterPreserveBf16Boundaries) {
    constexpr int n=1024, h=2048;
    CudaVector<float> x(n*h), packed(n*h), routed(n*h), scores(n*8);
    CudaVector<int> ranks(n);
    const auto input=test_utils::random_uniform(n*h,31);
    auto weights=test_utils::random_uniform(n*8,43,0.f,.5f);
    x.upload(input);
    scores.upload(weights);
    portable::round_scores(scores,n);
    const auto bf=[](float v) { return float(__nv_bfloat16(v)); };
    for(auto& weight:weights) weight=bf(weight);
    std::vector<float> actual, expected(n*h);
    std::vector<int> slots(n);
    // Three overlapping expert sets with distinct ranks per token.
    for(int pass=0;pass<3;++pass) {
        int rows=0;
        for(int token=0;token<n;++token)
            if(pass==0 || (pass==1 && token%3) || (pass==2 && token==n-1))
                slots[rows++]=8*token+((token+pass)%8);
        ranks.upload(slots);
        ASSERT_EQ(cudaStreamSynchronize(nullptr),cudaSuccess);
        portable::gather_rows(x,packed,ranks,rows,stream);
        portable::scatter_rows(packed,routed,scores,ranks,rows,stream);
        ASSERT_EQ(cudaStreamSynchronize(stream),cudaSuccess);
        packed.download(actual);
        for(int i=0;i<rows;++i) {
            const int offset=h*(slots[i]/8);
            ASSERT_EQ(std::memcmp(actual.data()+h*i,input.data()+offset,h*sizeof(float)),0);
            for(int j=offset;j<offset+h;++j)
                expected[j]=bf(expected[j]+bf(input[j]*weights[slots[i]]));
        }
        routed.download(actual);
        ASSERT_EQ(std::memcmp(expected.data(),actual.data(),actual.size()*sizeof(float)),0);
    }
}

TEST_F(Q4WideCuda, NativePanelsAndRaggedExpertDots) {
    constexpr int m=37,n=512,k=2048;
    CudaVector<float> x(m*k),y(m*n),ref(m*n),scales(n*k/16);
    CudaVector<__nv_bfloat16> weights(n*k);
    CudaVector<uint8_t> codes(n*k/2);
    CudaVector<int> flag(1);
    auto w=test_utils::random_uniform(n*k,303);
    weights.upload(std::vector<__nv_bfloat16>(w.begin(),w.end()));
    std::vector<uint8_t> bytes(n*k/2);
    std::mt19937 rng(246);
    for(auto& u:bytes) u=uint8_t(rng());
    codes.upload(bytes);
    scales.upload(test_utils::random_uniform(n*k/16,909,.25f,1.f));
    x.upload(test_utils::random_normal(m*k,124));
    std::vector<float> a,b;
    for(int i=0;i<m;++i)
        launch_bf16_gemv_batched(weights.d_ptr,x.d_ptr+i*k,ref.d_ptr+i*n,n,k,1,nullptr,true);
    launch_bf16_gemv_batched(weights.d_ptr,x,y,n,k,m,nullptr,true);
    ref.download(a);
    y.download(b);
    ASSERT_EQ(0,std::memcmp(a.data(),b.data(),m*n*sizeof(float)));
    E2m1Gemm op{m,n,k,.375f,1.125f,{x,m*k*sizeof(float)},{codes,n*k/2},
        {scales,n*k/16*sizeof(float)},{ref,m*n*sizeof(float)},{flag,sizeof(int)}};
    ASSERT_EQ(cudaSuccess,launch_e2m1_gemm(op,nullptr,false,true,false));
    op.y.data=y.d_ptr;
    ASSERT_EQ(cudaSuccess,launch_e2m1_gemm(op,nullptr,false,true,true));
    ref.download(a);
    y.download(b);
    ASSERT_EQ(0,std::memcmp(a.data(),b.data(),m*n*sizeof(float)));
}

TEST_F(Q4WideCuda, FusedGdnMatchesEveryIntermediateAndStateByte) {
    using namespace blackwell::ssm;
    constexpr int h=2048, n=4096, d=8192, steps=3;
    CudaVector<__nv_bfloat16> matrices((d+n+64)*h), params(d*4+64+128);
    const auto fill=[](CudaVector<__nv_bfloat16>& dst, int seed, float scale) {
        auto src=test_utils::random_uniform(dst.num_elements,seed,-scale,scale);
        dst.upload(std::vector<__nv_bfloat16>(src.begin(),src.end()));
    };
    fill(matrices,812,.05f);
    fill(params,813,1.f);
    auto* p=matrices.d_ptr;
    auto* t=params.d_ptr;
    Q4GdnWeights w{p,p+d*h,p+(d+n)*h,p+(d+n+32)*h,
                   t,t+d*4,t+d*4+32,t+d*4+64};
    CudaVector<float> x(h*steps), promoted(params.num_elements),
        hist(3*d), hist2(3*d), state(n*128), state2(n*128),
        ref(Q4GdnWeights::work_words), actual(Q4GdnWeights::work_words),
        expected(n), gated(n);
    x.upload(test_utils::random_normal(h*steps,814));
    for(auto* u : {&hist,&hist2}) u->upload(test_utils::random_uniform(3*d,815));
    for(auto* u : {&state,&state2}) u->upload(test_utils::random_normal(n*128,816,.15f));
    ASSERT_EQ(cudaSuccess,cudaDeviceSynchronize());
    const auto compare=[](CudaVector<float>& a, CudaVector<float>& b) {
        std::vector<float> left,right;
        a.download(left);
        b.download(right);
        EXPECT_EQ(0,std::memcmp(left.data(),right.data(),left.size()*sizeof(float)));
    };
    auto* conv=promoted.d_ptr;
    launch_bf16_to_f32(t,conv,int(params.num_elements),stream);
    auto* raw=ref.d_ptr;
    auto* z=raw+d;
    auto* a=z+n;
    auto* b=a+32;
    auto* qkv=b+32;
    auto* q=qkv+d;
    auto* k=q+n;
    auto* v=k+n;
    auto* out=v+n;
    for(int i=0;i<steps;++i) {
        SCOPED_TRACE(i);
        auto* input=x.d_ptr+h*i;
        launch_bf16_gemv_batched(w.qkv,input,raw,d,h,1,stream,true);
        launch_bf16_gemv_batched(w.z,input,z,n,h,1,stream,true);
        launch_bf16_gemv_batched(w.a,input,a,32,h,1,stream,true);
        launch_bf16_gemv_batched(w.b,input,b,32,h,1,stream,true);
        launch_q4_gdn_inputs(raw,hist,conv,qkv,b,stream);
        launch_ssm_split_norm_broadcast(qkv,q,k,v,16,32,128,stream);
        launch_q4_columns(q,k,v,a,conv+d*4,conv+d*4+32,b,state,out,1,stream);
        launch_q4_gdn_norm(out,z,conv+d*4+64,expected,stream);
        ASSERT_EQ(cudaSuccess,cudaGetLastError());
        ASSERT_EQ(cudaSuccess,launch_q4_gdn_decode(w,input,hist2,state2,actual,gated,stream));
        ASSERT_EQ(cudaSuccess,cudaStreamSynchronize(stream));
        compare(ref,actual);
        compare(hist,hist2);
        compare(state,state2);
        compare(expected,gated);
    }
}

TEST_F(Q4WideCuda, OrderedRecurrentColumns) {
    constexpr int t=63, h=32, d=128, n=h*d;
    CudaVector<float> q(t*n),k(t*n),v(t*n),dt(t*h),bias(h),log_a(h),beta(t*h),
        state(n*d),shadow(n*d),out(t*n),ref(t*n);
    q.upload(test_utils::random_normal(t*n,2,.015f));
    k.upload(test_utils::random_normal(t*n,3,.08f));
    v.upload(test_utils::random_normal(t*n,4));
    dt.upload(test_utils::random_normal(t*h,5));
    bias.upload(test_utils::random_normal(h,6));
    log_a.upload(test_utils::random_normal(h,7));
    beta.upload(test_utils::random_uniform(t*h,8,0.f,1.f));
    auto initial=test_utils::random_normal(n*d,9);
    state.upload(initial);
    shadow.upload(initial);
    for(int i=0;i<t;++i)
        blackwell::ssm::launch_selective_scan_update(q.d_ptr+i*n,k.d_ptr+i*n,v.d_ptr+i*n,nullptr,
            dt.d_ptr+i*h,bias,log_a,beta.d_ptr+i*h,state,ref.d_ptr+i*n,h,d,d,false);
    blackwell::ssm::launch_q4_columns(q,k,v,dt,bias,log_a,beta,shadow,out,t);
    std::vector<float> a,b;
    ref.download(a);
    out.download(b);
    EXPECT_EQ(0,std::memcmp(a.data(),b.data(),t*n*sizeof(float)));
    state.download(a);
    shadow.download(b);
    EXPECT_EQ(0,std::memcmp(a.data(),b.data(),n*d*sizeof(float)));
}

TEST_F(Q4WideCuda, WideAndNativeShareCausalBf16HistoryAcrossDecode) {
    using blackwell::kv::Phase;
    // 3 legacy rows, one 64-row intra-head slice, one decode and a ragged
    // pointer continuation. Queries after decode consume every prior page.
    constexpr int n=77;
    CudaVector<float> keys(n*512),values(n*512),query(n*4096),gate(n*4096),output(n*4096);
    CudaVector<int> selected(n*2051);
    CudaVector<float> scratch(64*8720/sizeof(float));
    keys.upload(test_utils::random_uniform(n*512,201));
    values.upload(test_utils::random_uniform(n*512,301));
    query.upload(test_utils::random_uniform(n*4096,401));
    gate.upload(test_utils::random_uniform(n*4096,501));
    std::vector<int> ids(n*2051,-1);
    for (int p=0;p<n;++p)
        for (int t=0;t<=p;++t) ids[p*2051+t]=p-t;
    selected.upload(ids);
    std::vector<float> control;
    for (bool wide : {false,true}) {
        QsaCache cache(n,KvMode::gpu,wide ? QsaPath::pointer : QsaPath::normal);
        ASSERT_EQ(cudaMemsetAsync(output.d_ptr,0xff,n*4096*sizeof(float)),cudaSuccess);
        int start=0;
        for (int rows : {3,64,1,9}) {
            cache.begin(start,rows,rows==1 ? Phase::decode : Phase::prefill);
            for (int layer=0;layer<10;++layer) {
                if (wide && rows>8) {
                    cache.connected(layer,start,rows,keys.d_ptr+512*start,values.d_ptr+512*start,
                        query.d_ptr+4096*start,selected.d_ptr+2051*start,gate.d_ptr+4096*start,
                        output.d_ptr+4096*start,{scratch.d_ptr,scratch.num_elements},
                        rows==64 ? QsaPath::intra_heads : QsaPath::pointer);
                } else {
                    for (int i=start;i<start+rows;++i)
                        cache.attend(layer,i,keys.d_ptr+512*i,values.d_ptr+512*i,query.d_ptr+4096*i,
                            selected.d_ptr+2051*i,gate.d_ptr+4096*i,output.d_ptr+4096*i);
                }
            }
            cache.seal();
            ASSERT_EQ(cudaStreamSynchronize(nullptr),cudaSuccess);
            cache.commit();
            start+=rows;
        }
        EXPECT_EQ(cache.stats().d2h,4*sizeof(int));
        EXPECT_EQ(cache.stats().packed,0u);
        if (!wide) {
            output.download(control);
            for (float v : control) ASSERT_TRUE(std::isfinite(v));
        } else {
            std::vector<float> actual;
            output.download(actual);
            EXPECT_EQ(std::memcmp(control.data(),actual.data(),n*4096*sizeof(float)),0);
        }
    }
}

TEST_F(Q4WideCuda, WideTransactionRollsBackPagesAndRecurrence) {
    using blackwell::kv::Phase;
    DecoderState state(1025,KvMode::gpu,QsaPath::pointer);
    const std::vector<uint32_t> tokens(1024,21);
    CudaVector<float> k(64*512),v(64*512),q(64*4096),gate(64*4096),out(64*4096);
    CudaVector<int> ids(64*2051);
    CudaVector<float> scratch(64*8720/sizeof(float));
    std::vector<int> selected(64*2051,-1);
    for(int i=0;i<64;++i) selected[i*2051]=0;
    ids.upload(selected);
    auto run=[&](bool fail) {
        state.transaction(tokens,[&](int position) {
            EXPECT_EQ(position,0);
            float value=1.f;
            ASSERT_EQ(cudaMemcpy(&value,state.recurrent(0),sizeof(value),cudaMemcpyDeviceToHost),cudaSuccess);
            EXPECT_EQ(value,0.f);
            ASSERT_EQ(cudaMemsetAsync(state.recurrent(0),1,sizeof(float)),cudaSuccess);
            for(int layer=0;layer<10;++layer) {
                for(int p=0;p<1024;p+=64)
                    state.cache()->connected(layer,p,64,k,v,q,ids,gate,out,
                        {scratch.d_ptr,scratch.num_elements},QsaPath::pointer);
                if(fail && layer==1) throw std::bad_alloc();
            }
        },Phase::prefill);
    };
    const auto before=state.cache()->stats();
    ASSERT_THROW(run(true),std::bad_alloc);
    EXPECT_EQ(state.position(),0u);
    EXPECT_EQ(state.cache()->stats().available_device,before.available_device);
    EXPECT_EQ(state.cache()->stats().live_device,before.live_device);
    ASSERT_NO_THROW(run(false));
    EXPECT_EQ(state.position(),1024u);
    EXPECT_EQ(state.cache()->stats().d2h,sizeof(int));
    state.reset();
    EXPECT_EQ(state.position(),0u);
    EXPECT_EQ(state.cache()->stats().live_device,0u);
}
} // namespace
#endif
