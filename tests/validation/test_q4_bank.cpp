#ifdef BLACKWELL_Q4_DRAFTS
#include "common/cuda_test_utils.h"
#include "core/q4_record.h"
#include "kernels/bf16_linear.cuh"
#include "kernels/q4_gemm.cuh"
#include "kernels/q4_ple.cuh"
#include "kernels/q4_portable.cuh"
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
