#ifdef BLACKWELL_Q4_DRAFTS
#include "common/cuda_test_utils.h"
#include "core/memory_pool.h"
#include "core/q4_record.h"
#include "kernels/bf16_linear.cuh"
#include "kernels/q4_gemm.cuh"
#include "kernels/q4_ple.cuh"
#include "kernels/q4_portable.cuh"
#include <array>
#include <bit>
#include <cstring>
#include <limits>
#include <numeric>

namespace {
using namespace blackwell::qwen4;
using Q4BankCuda = test_utils::CudaStreamTest;

void same_bytes(const CudaVector<float>& expected, const CudaVector<float>& actual) {
    std::vector<float> a,b;
    expected.download(a);
    actual.download(b);
    ASSERT_EQ(a.size(),b.size());
    ASSERT_TRUE(std::any_of(a.begin(),a.end(),[](float v) { return v!=0.f; }));
    ASSERT_TRUE(std::all_of(a.begin(),a.end(),[](float v) { return std::isfinite(v); }));
    ASSERT_EQ(0,std::memcmp(a.data(),b.data(),a.size()*sizeof(float)));
}

TEST_F(Q4BankCuda, DecodeGraphRebindsSlotsScratchAndPermutation) {
    constexpr int n=BankGroup::capacity, h=BankGroup::hidden, inner=BankGroup::inner;
    using R=Nvfp4Record;
    CudaVector<uint8_t> slots(n*R::stride);
    CudaVector<float> x(2*h), scores(2*n), scales(2*n*R::scales), restored(4*n*h),
        pair(4*n*inner), down(2*n*h), routed(2*h), ref_pair(2*n*inner), ref_down(n*h), ref(h);
    CudaVector<int> flag(2), ref_flag(1);
    std::mt19937 rng(347);
    std::vector<uint8_t> bytes(slots.num_elements);
    for (int j=0;j<n;++j) {
        auto* record=bytes.data()+j*R::stride;
        for (size_t i=0;i<R::packed;++i) record[i]=uint8_t(rng());
        for (size_t i=0;i<R::scales;++i) record[R::packed+i]=uint8_t(1+rng()%56);
    }
    slots.upload(bytes);
    x.upload(test_utils::random_normal(2*h,991));
    scores.upload({.341f,.245f,.174f,.112f,.060f,.040f,.021f,.007f,
                   .388f,.217f,.160f,.111f,.063f,.033f,.017f,.011f});
    portable::round_scores(scores.d_ptr);
    portable::round_scores(scores.d_ptr+n);
    ASSERT_EQ(cudaGetLastError(),cudaSuccess);
    flag.upload({0,0});
    ref_flag.upload({0});
    ASSERT_EQ(cudaSuccess,cudaStreamSynchronize(nullptr));

    DecodeGraph graph;
    ASSERT_EQ(cudaErrorInvalidValue,graph.initialize(nullptr));
    ASSERT_EQ(cudaSuccess,graph.initialize(stream));
    ASSERT_EQ(cudaErrorInvalidValue,graph.initialize(stream));
    NativeExpertGraphs native;
    ASSERT_EQ(cudaErrorInvalidValue,native.initialize(nullptr));
    ASSERT_EQ(cudaSuccess,native.initialize(stream));
    ASSERT_EQ(cudaErrorInvalidValue,native.initialize(stream));
    NativeExpertGraphs fused;
    ASSERT_EQ(cudaSuccess,fused.initialize(stream,true));
    std::array<int,n> order{5,0,6,2,7,3,1,4};
    BankGroup g{};
    for (int pass=0;pass<2;++pass) {
        g.count=n;
        g.input=x.d_ptr+pass*h;
        g.scales=scales.d_ptr+pass*n*R::scales;
        g.restored=restored.d_ptr+pass*2*n*h;
        g.gate_up=pair.d_ptr+pass*2*n*inner;
        g.down=down.d_ptr+pass*n*h;
        g.invalid=flag.d_ptr+pass;
        for (int i=0;i<n;++i) {
            auto& e=g.experts[i];
            e.record=slots.d_ptr+((i*3+pass)%n)*R::stride;
            e.end=i+1;
            for (int p=0;p<3;++p) {
                e.factors[2*p]=.0011f*(1+p+i+pass);
                e.factors[2*p+1]=.0043f*(3-p+i+pass);
            }
        }
        auto direct=g;
        direct.down=ref_down;
        direct.gate_up=ref_pair;
        direct.invalid=ref_flag;
        const auto* prob=scores.d_ptr+pass*n;
        auto* dst=routed.d_ptr+pass*h;
        auto duplicate=order;
        duplicate[0]=duplicate[1];
        EXPECT_EQ(cudaErrorInvalidValue,launch_decode_group(g,duplicate.data(),prob,dst,stream,&graph));
        ASSERT_EQ(cudaSuccess,launch_decode_group(direct,order.data(),prob,ref,stream));
        ASSERT_EQ(cudaSuccess,cudaMemsetAsync(g.scales,0xff,n*R::scales*sizeof(float),stream));
        ASSERT_EQ(cudaSuccess,cudaMemsetAsync(g.restored,0xff,2*n*h*sizeof(float),stream));
        ASSERT_EQ(cudaSuccess,launch_decode_group(g,order.data(),prob,dst,stream,&graph));
        ASSERT_EQ(cudaSuccess,cudaStreamSynchronize(stream));
        auto equal=[&](const CudaVector<float>& oracle, const float* actual) {
            std::vector<float> a;
            oracle.download(a);
            std::vector<float> b(a.size());
            ASSERT_EQ(cudaSuccess,cudaMemcpy(b.data(),actual,b.size()*sizeof(float),cudaMemcpyDeviceToHost));
            ASSERT_TRUE(std::any_of(a.begin(),a.end(),[](float v) { return v!=0.f; }));
            ASSERT_TRUE(std::all_of(a.begin(),a.end(),[](float v) { return std::isfinite(v); }));
            ASSERT_EQ(0,std::memcmp(a.data(),b.data(),a.size()*sizeof(float)));
        };
        ASSERT_NO_FATAL_FAILURE(equal(ref_pair,g.gate_up));
        ASSERT_NO_FATAL_FAILURE(equal(ref_down,g.down));
        ASSERT_NO_FATAL_FAILURE(equal(ref,dst));
        // A terminal inline projection must never consume the old scale workspace.
        ASSERT_EQ(cudaSuccess,cudaMemsetAsync(g.scales,0xff,n*R::scales*sizeof(float),stream));
        ASSERT_EQ(cudaSuccess,cudaMemsetAsync(g.gate_up,0xff,2*n*inner*sizeof(float),stream));
        ASSERT_EQ(cudaSuccess,cudaMemsetAsync(g.down,0xff,n*h*sizeof(float),stream));
        ASSERT_EQ(cudaSuccess,cudaMemsetAsync(dst,0xff,h*sizeof(float),stream));
        ASSERT_EQ(cudaSuccess,fused.replay(g,255,true,order.data(),prob,dst,stream));
        ASSERT_EQ(cudaSuccess,cudaStreamSynchronize(stream));
        ASSERT_NO_FATAL_FAILURE(equal(ref_pair,g.gate_up));
        ASSERT_NO_FATAL_FAILURE(equal(ref_down,g.down));
        ASSERT_NO_FATAL_FAILURE(equal(ref,dst));
        EXPECT_EQ(cudaErrorInvalidValue,native.replay(g,255,true,duplicate.data(),prob,dst,stream));
        EXPECT_EQ(cudaErrorInvalidValue,native.replay(g,255,true,order.data(),prob,dst,nullptr));
        ASSERT_EQ(cudaSuccess,cudaMemsetAsync(g.down,0xff,n*h*sizeof(float),stream));
        ASSERT_EQ(cudaSuccess,cudaMemsetAsync(g.gate_up,0xff,2*n*inner*sizeof(float),stream));
        ASSERT_EQ(cudaSuccess,cudaMemsetAsync(dst,0xff,h*sizeof(float),stream));
        ASSERT_EQ(cudaSuccess,native.replay(g,255,true,order.data(),prob,dst,stream));
        std::reverse(order.begin(),order.end());
        ASSERT_EQ(cudaSuccess,cudaStreamSynchronize(stream));
        ASSERT_NO_FATAL_FAILURE(equal(ref_pair,g.gate_up));
        ASSERT_NO_FATAL_FAILURE(equal(ref_down,g.down));
        ASSERT_NO_FATAL_FAILURE(equal(ref,dst));
    }
    std::vector<int> status;
    flag.download(status);
    EXPECT_EQ(status,std::vector<int>({0,0}));
    // Bad data in the last rank marks only this invocation's status.
    auto* bad=slots.d_ptr+(g.experts[n-1].record-slots.d_ptr)+R::packed;
    ASSERT_EQ(cudaSuccess,cudaMemsetAsync(bad,0,1,stream));
    ASSERT_EQ(cudaSuccess,launch_decode_group(g,order.data(),scores,routed,stream,&graph));
    ASSERT_EQ(cudaSuccess,cudaStreamSynchronize(stream));
    flag.download(status);
    EXPECT_EQ(status,std::vector<int>({0,1}));
    slots.upload(bytes);
    ASSERT_EQ(cudaSuccess,cudaStreamSynchronize(nullptr));
    ASSERT_EQ(cudaSuccess,launch_decode_group(g,order.data(),scores,routed,stream,&graph));
    ASSERT_EQ(cudaSuccess,cudaStreamSynchronize(stream));
    flag.download(status);
    EXPECT_EQ(status,std::vector<int>({0,1}));
}

TEST_F(Q4BankCuda, SharedProjectionMatchesRoundedProjectionsAndActivation) {
    constexpr int h=BankGroup::hidden, n=BankGroup::inner;
    CudaVector<__nv_bfloat16> weights((2*n+1)*h);
    auto w=test_utils::random_uniform(weights.num_elements,727);
    weights.upload(std::vector<__nv_bfloat16>(w.begin(),w.end()));
    auto* g=weights.d_ptr;
    auto* u=g+n*h;
    auto* s=u+n*h;
    CudaVector<float> x(h),gate(n),up(n),ref_mid(n),ref_scalar(1),mid(n),scalar(1);
    x.upload(test_utils::random_normal(h,81));
    ASSERT_EQ(cudaSuccess,cudaStreamSynchronize(nullptr));
    launch_bf16_gemv_batched(g,x,gate,n,h,1,stream,true);
    launch_bf16_gemv_batched(u,x,up,n,h,1,stream,true);
    portable::swiglu(gate,up,ref_mid,false,stream,true);
    launch_bf16_gemv_batched(s,x,ref_scalar,1,h,1,stream,true);
    portable::shared_projection(g,u,s,x,mid,scalar,stream);
    ASSERT_EQ(cudaSuccess,cudaGetLastError());
    ASSERT_EQ(cudaSuccess,cudaStreamSynchronize(stream));
    same_bytes(ref_mid,mid);
    same_bytes(ref_scalar,scalar);
}

TEST_F(Q4BankCuda, OrderedPanelsAndTailMatchSingleRowProjections) {
    constexpr int n=2048;
    for (int k : {2048,4096}) {
        CudaVector<__nv_bfloat16> weights(n*k);
        auto w=test_utils::random_uniform(n*k,303);
        weights.upload(std::vector<__nv_bfloat16>(w.begin(),w.end()));
        for (int m : {64,67}) {
            SCOPED_TRACE(m);
            CudaVector<float> x(m*k),y(m*n),ref(m*n);
            x.upload(test_utils::random_normal(m*k,124));
            ASSERT_EQ(cudaStreamSynchronize(nullptr),cudaSuccess);
            for (int i=0;i<m;++i)
                launch_bf16_gemv_batched(weights.d_ptr,x.d_ptr+i*k,ref.d_ptr+i*n,n,k,1,stream,true);
            launch_bf16_gemv_batched(weights.d_ptr,x,y,n,k,m,stream,true);
            ASSERT_EQ(cudaStreamSynchronize(stream),cudaSuccess);
            same_bytes(ref,y);
        }
    }
}

// Use the separate pre-bank launches for each expert. The oracle gathers
// on the host and uses the original one-warp-per-dot native kernels.
void native_expert(const BankGroup::Entry& e, int rows, float* input, float* gate,
                   float* up, float* down, cudaStream_t stream) {
    constexpr int h=2048, inner=512;
    using R=Nvfp4Record;
    CudaVector<float> scales(R::scales), restored(rows*h), mid(rows*inner);
    CudaVector<uint8_t> codes(rows*h/2), blocks(rows*h/16);
    CudaVector<int> status(7);
    ASSERT_EQ(cudaStreamSynchronize(nullptr),cudaSuccess);
    ASSERT_EQ(cudaSuccess,launch_ple_decode({e.record+R::block_offset(0),R::scales},
        {scales.d_ptr,R::scales},1.f,{status.d_ptr,1},stream));
    auto dot=[&](int p, float* x, float* y, int n, int k) {
        const size_t count=size_t(rows)*k;
        const float input_scale=e.factors[2*p];
        ASSERT_EQ(cudaSuccess,launch_nvfp4_activation({rows,k,input_scale,
            {x,count*sizeof(float)},{codes.d_ptr,count/2},{blocks.d_ptr,count/16},
            {restored.d_ptr,count*sizeof(float)},{status.d_ptr+1+2*p,sizeof(int)}},stream,true));
        ASSERT_EQ(cudaSuccess,launch_e2m1_gemm({rows,n,k,input_scale,e.factors[2*p+1],
            {restored.d_ptr,count*sizeof(float)},{e.record+R::weight_offset(p),R::packed/3},
            {scales.d_ptr+p*R::scales/3,R::scales/3*sizeof(float)},
            {y,size_t(rows)*n*sizeof(float)},{status.d_ptr+2+2*p,sizeof(int)}},stream,false,true,false));
    };
    ASSERT_NO_FATAL_FAILURE(dot(1,input,gate,inner,h));
    ASSERT_NO_FATAL_FAILURE(dot(2,input,up,inner,h));
    portable::swiglu(gate,up,mid,true,stream,true,rows);
    ASSERT_NO_FATAL_FAILURE(dot(0,mid,down,h,inner));
    ASSERT_EQ(cudaStreamSynchronize(stream),cudaSuccess);
    std::vector<int> invalid;
    status.download(invalid);
    ASSERT_EQ(invalid,std::vector<int>(7));
}

TEST_F(Q4BankCuda, DecodeGroupMatchesEightNativeExpertsAndOrderedScatter) {
    constexpr int n=8, h=2048, inner=512;
    using R=Nvfp4Record;
    CudaVector<uint8_t> slots(16*R::stride);
    CudaVector<float> x(h), scales(n*R::scales), restored(2*n*h), pair(2*n*inner),
        down(n*h), routed(h), scores(n), ref_pair(2*n*inner), ref_down(n*h), ref_routed(h);
    CudaVector<int> flag(1), ranks(n);
    auto input=test_utils::random_normal(h,301);
    x.upload(input);
    scores.upload({.341f,.245f,.174f,.112f,.060f,.040f,.021f,.007f});
    portable::round_scores(scores);
    ASSERT_EQ(cudaGetLastError(),cudaSuccess);
    std::vector<uint8_t> bytes(slots.num_elements);
    BankGroup g{};
    g.count=n;
    g.input=x;
    g.scales=scales;
    g.restored=restored;
    g.gate_up=pair;
    g.down=down;
    g.invalid=flag;
    std::mt19937 rng(541);
    for (int i=0;i<n;++i) {
        auto& e=g.experts[i];
        const size_t offset=((i*7+3)%16)*R::stride; // Sparse, non-monotone slot order.
        e.record=slots.d_ptr+offset;
        e.end=i+1;
        for (int p=0;p<3;++p) {
            e.factors[2*p]=.0011f*(1+p+i);
            e.factors[2*p+1]=.0043f*(3-p+i);
        }
        for (size_t j=0;j<R::packed;++j) bytes[offset+j]=uint8_t(rng());
        for (size_t j=0;j<R::scales;++j) bytes[offset+R::packed+j]=uint8_t(1+rng()%56);
    }
    slots.upload(bytes);
    for (int i=0;i<n;++i)
        ASSERT_NO_FATAL_FAILURE(native_expert(g.experts[i],1,x.d_ptr,ref_pair.d_ptr+i*inner,
            ref_pair.d_ptr+(n+i)*inner,ref_down.d_ptr+i*h,stream));
    NativeExpertGraphs native;
    ASSERT_EQ(cudaSuccess,native.initialize(stream));
    NativeExpertGraphs fused;
    ASSERT_EQ(cudaSuccess,fused.initialize(stream,true));
    std::array<int,n> order{5,0,6,2,7,3,1,4};
    const auto run=[&](int expected) {
        ASSERT_EQ(cudaStreamSynchronize(nullptr),cudaSuccess);
        // All provisional data must be overwritten, even on a sticky error.
        for (auto* buffer : {&scales,&restored,&pair,&down,&routed})
            ASSERT_EQ(cudaSuccess,cudaMemsetAsync(buffer->d_ptr,0xff,buffer->num_elements*sizeof(float),stream));
        ASSERT_EQ(cudaSuccess,launch_decode_group(g,order.data(),scores,routed,stream));
        ASSERT_EQ(cudaStreamSynchronize(stream),cudaSuccess);
        std::vector<int> status;
        flag.download(status);
        ASSERT_EQ(status[0],expected);
        for (auto* buffer : {&scales,&restored,&pair,&down,&routed}) {
            std::vector<float> data;
            buffer->download(data);
            ASSERT_TRUE(std::all_of(data.begin(),data.end(),[](float v) { return std::isfinite(v); }));
        }
    };
    for (int pass=0;pass<2;++pass) {
        ranks.upload(std::vector<int>(order.begin(),order.end()));
        ASSERT_EQ(cudaStreamSynchronize(nullptr),cudaSuccess);
        ASSERT_EQ(cudaSuccess,cudaMemsetAsync(ref_routed.d_ptr,0,h*sizeof(float),stream));
        for (int i=0;i<n;++i)
            portable::scatter_bf16(ref_down.d_ptr+i*h,ranks.d_ptr+i,scores,ref_routed,stream);
        ASSERT_EQ(cudaGetLastError(),cudaSuccess);
        ASSERT_NO_FATAL_FAILURE(run(0));
        same_bytes(ref_pair,pair);
        same_bytes(ref_down,down);
        same_bytes(ref_routed,routed);
        // Every mixed shape with nonconsecutive residents, including hits
        // near the end. Poison outputs so a missing phase cannot pass.
        for (unsigned hits : {0x80u,0x21u,0x49u,0xaau,0xd3u,0x7eu,0xfeu}) {
            SCOPED_TRACE(hits);
            ASSERT_EQ(cudaSuccess,cudaMemsetAsync(down.d_ptr,0xff,n*h*sizeof(float),stream));
            ASSERT_EQ(cudaSuccess,cudaMemsetAsync(routed.d_ptr,0xff,h*sizeof(float),stream));
            auto resident = g;
            for (int i=0;i<n;++i)
                if (!(hits & (1u<<i))) resident.experts[i].record = nullptr;
            ASSERT_EQ(cudaSuccess,launch_decode_subset(resident,hits,stream));
            ASSERT_EQ(cudaSuccess,launch_decode_subset(g,0xffu^hits,stream));
            ASSERT_EQ(cudaSuccess,launch_decode_scatter(g.down,order.data(),scores,routed,stream));
            ASSERT_EQ(cudaStreamSynchronize(stream),cudaSuccess);
            same_bytes(ref_down,down);
            same_bytes(ref_routed,routed);
            for (auto* exec : {&native,&fused}) {
                ASSERT_EQ(cudaSuccess,cudaMemsetAsync(down.d_ptr,0xff,n*h*sizeof(float),stream));
                ASSERT_EQ(cudaSuccess,cudaMemsetAsync(routed.d_ptr,0xff,h*sizeof(float),stream));
                ASSERT_EQ(cudaSuccess,exec->replay(resident,hits,false,nullptr,nullptr,nullptr,stream));
                ASSERT_EQ(cudaSuccess,exec->replay(g,0xffu^hits,true,order.data(),scores,routed,stream));
                ASSERT_EQ(cudaStreamSynchronize(stream),cudaSuccess);
                same_bytes(ref_down,down);
                same_bytes(ref_routed,routed);
            }
        }
        std::reverse(order.begin(),order.end());
    }

    auto invalid=[&](BankGroup bad) {
        EXPECT_EQ(cudaErrorInvalidValue,launch_decode_group(bad,order.data(),scores,routed,stream));
        EXPECT_EQ(cudaErrorInvalidValue,native.replay(bad,255,true,order.data(),scores,routed,stream));
    };
    auto bad=g;
    --bad.count;
    invalid(bad);
    bad=g;
    ++bad.experts[4].end;
    invalid(bad);
    bad=g;
    bad.experts[7].factors[5]=std::numeric_limits<float>::infinity();
    invalid(bad);
    bad=g;
    ++bad.restored;
    invalid(bad);
    const int first=order[0];
    for (int rank : {-1,n,order[1]}) {
        order[0]=rank;
        invalid(g);
    }
    order[0]=first;
    EXPECT_EQ(cudaErrorInvalidValue,launch_decode_group(g,nullptr,scores,routed,stream));
    for (unsigned mask : {0u,255u,256u}) {
        EXPECT_EQ(cudaErrorInvalidValue,launch_decode_subset(g,mask,stream));
        EXPECT_EQ(cudaErrorInvalidValue,native.replay(g,mask,false,nullptr,nullptr,nullptr,stream));
    }
    bad = g;
    bad.experts[0].end=8; // A compact row cannot alias another down row.
    EXPECT_EQ(cudaErrorInvalidValue,launch_decode_subset(bad,1,stream));
    EXPECT_EQ(cudaErrorInvalidValue,launch_decode_scatter(g.down,nullptr,scores,routed,stream));

    const auto tail=g.experts[7].record-slots.d_ptr+R::packed+R::scales-1;
    ASSERT_EQ(cudaSuccess,cudaMemset(slots.d_ptr+tail,0,1));
    ASSERT_NO_FATAL_FAILURE(run(1));
    // Fail on a different phase each time. The common sticky word and
    // ordered scatter must survive descriptor overwrite between phases.
    for (auto* exec : {&native,&fused}) {
        for (unsigned hits : {0x80u,0x7fu}) {
            ASSERT_EQ(cudaSuccess,cudaMemsetAsync(flag.d_ptr,0,sizeof(int),stream));
            ASSERT_EQ(cudaSuccess,exec->replay(g,hits,false,nullptr,nullptr,nullptr,stream));
            ASSERT_EQ(cudaSuccess,exec->replay(g,0xffu^hits,true,order.data(),scores,routed,stream));
            ASSERT_EQ(cudaSuccess,cudaStreamSynchronize(stream));
            std::vector<int> status;
            flag.download(status);
            EXPECT_EQ(status,std::vector<int>{1});
        }
    }
    slots.upload(bytes);
    ASSERT_NO_FATAL_FAILURE(run(1)); // A valid launch cannot clear an earlier failure.
    flag.upload({0});
    input[h-1]=std::numeric_limits<float>::quiet_NaN();
    x.upload(input);
    ASSERT_NO_FATAL_FAILURE(run(1));
    flag.upload({0});
    input[h-1]=0.f;
    x.upload(input);
    ASSERT_NO_FATAL_FAILURE(run(0));
}

TEST_F(Q4BankCuda, GpuResidencyMatchesOrderedDecodeAndPropagatesEarlyErrors) {
    using R = Nvfp4Record;
    constexpr int n = BankGroup::capacity, h = BankGroup::hidden, keys = 40*256;
    static constexpr int ids[n] = {0,2,17,68,92,190,224,255};
    static constexpr int slot[n] = {7,1,3,6,0,2,5,4};
    CudaVector<uint8_t> slots(16*R::stride);
    CudaVector<float> x(h), scales(n*R::scales), restored(2*n*h), pair(2*n*BankGroup::inner),
        down(n*h), routed(h), scores(n), ref_down(n*h), ref_routed(h);
    CudaVector<int> flag(1), early(1), ranks(n), directory(keys);
    CudaVector<BankGroup> provisional(1);
    PinnedHostPool pinned(sizeof(ResidencyPacket)+keys*sizeof(int));
    auto* packet = static_cast<ResidencyPacket*>(pinned.base());
    auto* projected = reinterpret_cast<int*>(packet+1);
    void* device = nullptr;
    ASSERT_EQ(cudaSuccess,cudaHostGetDevicePointer(&device,pinned.base(),0));
    auto* mapped = static_cast<ResidencyPacket*>(device);
    ResidencyView view{reinterpret_cast<int*>(mapped+1),nullptr,mapped,slots.d_ptr,16,provisional.d_ptr};
    BankGroup g{};
    g.count=n;
    g.input=x;
    g.scales=scales;
    g.restored=restored;
    g.gate_up=pair;
    g.down=down;
    g.invalid=flag;
    std::mt19937 rng(140);
    std::vector<uint8_t> bytes(slots.num_elements);
    for (int i=0;i<n;++i) {
        auto& e=g.experts[i];
        auto* record=bytes.data()+slot[i]*R::stride;
        e.record=slots.d_ptr+slot[i]*R::stride;
        e.end=i+1;
        for (int p=0;p<3;++p) {
            e.factors[2*p]=.0011f*(1+p+i);
            e.factors[2*p+1]=.0043f*(3-p+i);
        }
        for (size_t j=0;j<R::packed;++j) record[j]=uint8_t(rng());
        for (size_t j=0;j<R::scales;++j) record[R::packed+j]=uint8_t(1+rng()%56);
        std::memcpy(record+R::pair_offset(0),e.factors,sizeof(e.factors));
    }
    slots.upload(bytes);
    x.upload(test_utils::random_normal(h,103));
    scores.upload({.341f,.245f,.174f,.112f,.060f,.040f,.021f,.007f});
    portable::round_scores(scores);
    ASSERT_EQ(cudaSuccess,cudaGetLastError());
    ASSERT_EQ(cudaSuccess,cudaStreamSynchronize(nullptr));
    NativeExpertGraphs native;
    ASSERT_EQ(cudaSuccess,native.initialize(stream));
    std::array<int,n> order{5,0,6,2,7,3,1,4};
    auto ref=g;
    ref.down=ref_down;
    NativeExpertGraphs deferred;
    ASSERT_EQ(cudaSuccess,deferred.initialize(stream,false,ScatterPlacement::early));
    CudaVector<int> permutation(n);
    CudaVector<float> shared(h), ref_shared(h), merged(h), ref_merged(h), gate(1);
    const auto shared_input=test_utils::random_normal(h,1717);
    gate.upload({-.637f});
    auto lookup=g;
    lookup.invalid=early;
    // The early producer may use only the table and record bytes.
    for (auto& e:lookup.experts) e={};
    const auto run=[&](unsigned hits, int layer=0, int bad=-1) {
        SCOPED_TRACE(hits);
        std::memset(packet,0xcc,sizeof(*packet));
        if (!view.directory) {
            std::fill_n(projected,256,-1);
            int free=0;
            const auto path=delivery_path(view.delivery,n-std::popcount(hits));
            for (int i=0;i<n;++i) {
                if (hits & (1u<<i)) projected[view.stage ? i : ids[i]]=slot[i];
                else if (path==Delivery::sm || path==Delivery::direct) {
                    // Poison every missing VRAM copy. SM must overwrite it.
                    // Direct must produce valid results without consuming it.
                    projected[256+free++]=slot[i];
                    ASSERT_EQ(cudaSuccess,cudaMemsetAsync(slots.d_ptr+slot[i]*R::stride,0,R::stride,stream));
                }
            }
        }
        if (bad>=0) {
            const auto offset=slot[bad]*R::stride+R::packed+R::scales-1;
            ASSERT_EQ(cudaSuccess,cudaMemsetAsync(slots.d_ptr+offset,0,1,stream));
        }
        ASSERT_EQ(cudaSuccess,cudaMemsetAsync(g.down,0xff,n*h*sizeof(float),stream));
        ASSERT_EQ(cudaSuccess,cudaMemsetAsync(g.invalid,0,sizeof(int),stream));
        ASSERT_EQ(cudaSuccess,cudaMemsetAsync(lookup.invalid,0xff,sizeof(int),stream));
        ASSERT_EQ(cudaSuccess,lookup_residency(view,lookup,ranks.d_ptr,layer,stream));
        ASSERT_EQ(cudaSuccess,run_delivery(view,stream));
        // All hits or a direct mapped group leave only the sticky check and scatter.
        const bool direct=delivery_path(view.delivery,n-std::popcount(hits))==Delivery::direct;
        const unsigned terminal=direct ? 0u : (255u^hits);
        ASSERT_EQ(cudaSuccess,native.replay(g,terminal,true,order.data(),scores,routed,stream,early.d_ptr));
        ASSERT_EQ(cudaSuccess,cudaStreamSynchronize(stream));
        EXPECT_EQ(packet->hits,hits);
        unsigned miss=0;
        for (int i=0;i<n;++i) {
            const bool hit=(hits & (1u<<i))!=0;
            EXPECT_EQ(packet->slots[i],hit ? slot[i] : -1);
            if (!hit) {
                EXPECT_EQ(packet->missing[miss],i);
                ++miss;
            }
        }
        EXPECT_EQ(packet->count,miss);
        std::vector<int> status;
        early.download(status);
        EXPECT_EQ(status[0],int(bad>=0 && !(terminal & (1u<<bad))));
        flag.download(status);
        EXPECT_EQ(status[0],int(bad>=0));
        if (bad<0) {
            same_bytes(ref_down,down);
            same_bytes(ref_routed,routed);
        }
        if (view.delivery==Delivery::dma && !view.directory) {
            // Device permutation, all-hit fast path and delayed status must
            // agree with ordinary scatter even after a failed provisional row.
            auto test_view=view;
            test_view.order=permutation;
            const auto fifo=cudaStreamLegacy;
            ref_shared.upload(shared_input);
            portable::finish(ref_routed,ref_shared,gate,ref_merged,true,1,fifo);
            for (auto mode:{ScatterPlacement::graph,ScatterPlacement::fused,ScatterPlacement::early}) {
                SCOPED_TRACE(int(mode));
                const bool fused=mode!=ScatterPlacement::graph;
                const int* count=mode==ScatterPlacement::early ? &provisional.d_ptr->count : nullptr;
                shared.upload(shared_input);
                ASSERT_EQ(cudaSuccess,cudaMemsetAsync(g.down,0xff,n*h*sizeof(float),fifo));
                ASSERT_EQ(cudaSuccess,cudaMemsetAsync(merged.d_ptr,0xff,h*sizeof(float),fifo));
                ASSERT_EQ(cudaSuccess,lookup_residency(test_view,lookup,ranks,layer,fifo));
                ASSERT_EQ(cudaSuccess,run_delivery(test_view,fifo));
                if (count)
                    portable::decode_residual(down,permutation,scores,routed,nullptr,nullptr,shared,gate,
                                              merged,true,fifo,count,true);
                ASSERT_EQ(cudaSuccess,cudaMemsetAsync(g.invalid,0,sizeof(int),fifo));
                ASSERT_EQ(cudaSuccess,deferred.replay(g,terminal,true,order.data(),scores,routed,fifo,early));
                portable::decode_residual(down,permutation,scores,routed,early,flag,shared,gate,merged,fused,fifo,count);
                if (!fused) portable::finish(routed,shared,gate,merged,true,1,fifo);
                ASSERT_EQ(cudaSuccess,cudaGetLastError());
                ASSERT_EQ(cudaSuccess,cudaStreamSynchronize(fifo));
                flag.download(status);
                EXPECT_EQ(status[0],int(bad>=0));
                std::vector<int> actual;
                permutation.download(actual);
                EXPECT_TRUE(std::equal(order.begin(),order.end(),actual.begin()));
                if (bad<0) {
                    same_bytes(ref_shared,shared);
                    same_bytes(ref_merged,merged);
                }
            }
        }
        if (bad>=0) {
            slots.upload(bytes);
            ASSERT_EQ(cudaSuccess,cudaStreamSynchronize(nullptr));
        }
    };
    for (int pass=0;pass<2;++pass) {
        std::reverse(order.begin(),order.end());
        std::vector<int> top(n);
        for (int i=0;i<n;++i) top[order[i]]=ids[i];
        ranks.upload(top);
        ASSERT_EQ(cudaSuccess,cudaStreamSynchronize(nullptr));
        ASSERT_EQ(cudaSuccess,launch_decode_group(ref,order.data(),scores,ref_routed,stream));
        ASSERT_EQ(cudaSuccess,cudaStreamSynchronize(stream));
        for (unsigned hits : {0u,255u,0x80u,0x21u,0x49u,0xaau,0xd3u,0x7eu,0xfeu})
            ASSERT_NO_FATAL_FAILURE(run(hits));
    }
    ASSERT_NO_FATAL_FAILURE(run(0x80,0,7)); // bad resident, valid terminal
    ASSERT_NO_FATAL_FAILURE(run(0x7f,0,7)); // valid residents, bad terminal
    ASSERT_NO_FATAL_FAILURE(run(0xff,0,7)); // bad resident, scatter only
    ASSERT_NO_FATAL_FAILURE(run(0x80));     // clean retry

    // Seed a second layer. The preceding eight reservations retire even
    // ranks and retain four unrelated hits. Check the entire inverse map.
    view.directory=directory.d_ptr;
    std::vector<int> expected(keys,-1);
    for (int i=0;i<n;++i) {
        expected[256+ids[i]]=slot[i];
        if (i%2) expected[32+i]=8+i;
    }
    std::copy(expected.begin(),expected.end(),projected);
    ASSERT_NO_FATAL_FAILURE(run(0));
    for (int i=0;i<n;++i) {
        const int key=32+i;
        const int victim=i%2 ? key : 256+ids[i];
        projected[3*i]=victim;
        projected[3*i+1]=key;
        projected[3*i+2]=expected[victim];
        expected[victim]=-1;
        expected[key]=projected[3*i+2];
    }
    ASSERT_NO_FATAL_FAILURE(run(0xaa,1));
    std::vector<int> actual;
    directory.download(actual);
    EXPECT_EQ(actual,expected);

    // Reindex the same sorted expert records to a small contiguous host bank.
    PinnedHostPool host(n*R::stride);
    void* mirror=nullptr;
    ASSERT_EQ(cudaSuccess,cudaHostGetDevicePointer(&mirror,host.base(),0));
    CudaVector<DeliveryStage> stage(1);
    view.mapped_layer=static_cast<const uint8_t*>(mirror);
    view.directory=nullptr;
    view.stage=stage.d_ptr;
    std::vector<int> top(n);
    for (int i=0;i<n;++i) {
        top[order[i]]=i;
        std::memcpy(static_cast<uint8_t*>(host.base())+i*R::stride,bytes.data()+slot[i]*R::stride,R::stride);
    }
    ranks.upload(top);
    for (auto mode:{Delivery::sm,Delivery::direct,Delivery::adaptive,Delivery::promote}) {
        view.delivery=mode;
        for (unsigned hits:{0u,0x80u,0x21u,0x49u,0xaau,0xd3u,0x7eu,0xfeu,255u}) {
            slots.upload(bytes);
            ASSERT_EQ(cudaSuccess,cudaStreamSynchronize(nullptr));
            ASSERT_NO_FATAL_FAILURE(run(hits));
        }
    }
    auto& scale=static_cast<uint8_t*>(host.base())[7*R::stride+R::packed+R::scales-1];
    const auto saved=scale;
    for (auto mode:{Delivery::sm,Delivery::direct}) {
        view.delivery=mode;
        scale=0;
        ASSERT_NO_FATAL_FAILURE(run(0x7f,0,7));
        scale=saved;
        ASSERT_NO_FATAL_FAILURE(run(0x7f));
    }
}

TEST_F(Q4BankCuda, RaggedExpertTailsAndStickyFailure) {
    constexpr int h=2048, inner=512;
    constexpr int lengths[]={1,8,7,9,37,2,16,3};
    constexpr int rows=std::accumulate(std::begin(lengths),std::end(lengths),0);
    using R=Nvfp4Record;
    CudaVector<float> x(rows*h), packed(rows*h), restored(2*rows*h), scales(8*R::scales),
        gate_up(2*rows*inner), down(rows*h), ref_pair(2*rows*inner), ref_down(rows*h);
    CudaVector<uint8_t> bank(8*R::stride);
    CudaVector<int> ranks(rows), flag(1);
    auto input=test_utils::random_normal(rows*h,303);
    std::vector<float> gathered(rows*h);
    std::vector<int> order(rows);
    std::vector<uint8_t> bytes(bank.num_elements);
    std::mt19937 rng(71);
    BankGroup g{};
    g.count=8;
    g.input=x;
    g.ranks=ranks;
    g.restored=restored;
    g.scales=scales;
    g.gate_up=gate_up;
    g.down=down;
    g.invalid=flag;
    int pos=0;
    for (int i=0;i<8;++i) {
        auto& e=g.experts[i];
        e.record=bank.d_ptr+i*R::stride;
        for (int p=0;p<3;++p) {
            e.factors[2*p]=.0011f*(1+p+i);
            e.factors[2*p+1]=.0043f*(3-p+i);
        }
        auto* record=bytes.data()+i*R::stride;
        for (size_t j=0;j<R::packed;++j) record[j]=uint8_t(rng());
        for (size_t j=0;j<R::scales;++j) record[R::packed+j]=uint8_t(1+rng()%56);
        e.end=pos+lengths[i];
        for (;pos<e.end;++pos) {
            const int token=(pos*19)%rows;
            order[pos]=8*token+i;
            std::copy_n(input.data()+token*h,h,gathered.data()+pos*h);
        }
    }
    x.upload(input);
    bank.upload(bytes);
    ranks.upload(order);
    packed.upload(gathered);
    pos=0;
    for (int i=0;i<8;++i) {
        SCOPED_TRACE(i);
        ASSERT_NO_FATAL_FAILURE(native_expert(g.experts[i],lengths[i],packed.d_ptr+pos*h,
            ref_pair.d_ptr+pos*inner,ref_pair.d_ptr+(rows+pos)*inner,ref_down.d_ptr+pos*h,stream));
        pos=g.experts[i].end;
    }
    const auto run=[&](int expected) {
        ASSERT_EQ(cudaStreamSynchronize(nullptr),cudaSuccess);
        ASSERT_EQ(cudaSuccess,launch_bank_group(g,stream));
        ASSERT_EQ(cudaStreamSynchronize(stream),cudaSuccess);
        std::vector<int> invalid;
        flag.download(invalid);
        ASSERT_EQ(invalid[0],expected);
    };
    ASSERT_NO_FATAL_FAILURE(run(0));
    same_bytes(ref_pair,gate_up);
    same_bytes(ref_down,down);
    auto malformed=g;
    malformed.experts[7].end=malformed.experts[6].end;
    EXPECT_EQ(cudaErrorInvalidValue,launch_bank_group(malformed,stream));
    malformed=g;
    malformed.experts[0].factors[4]=std::numeric_limits<float>::infinity();
    EXPECT_EQ(cudaErrorInvalidValue,launch_bank_group(malformed,stream));

    // Last block of the last expert, then a valid launch before the join.
    auto* tail=bank.d_ptr+7*R::stride+R::packed+R::scales-1;
    ASSERT_EQ(cudaSuccess,cudaMemset(tail,0,1));
    ASSERT_NO_FATAL_FAILURE(run(1));
    bank.upload(bytes);
    ASSERT_NO_FATAL_FAILURE(run(1));
    flag.upload({0});
    input[0]=std::numeric_limits<float>::quiet_NaN();
    x.upload(input);
    ASSERT_NO_FATAL_FAILURE(run(1));
}
} // namespace
#endif
