#if defined(BLACKWELL_Q4_DRAFTS) && defined(BLACKWELL_QSA_RESEARCH)
#include "common/cuda_test_utils.h"
#include "core/q4_generation.h"
#include <cstring>

namespace {
using namespace blackwell::qwen4;
using Q4WideCuda = test_utils::CudaStreamTest;

TEST(Q4WideCpu, ResearchOptInDoesNotChangeAdmission) {
    EXPECT_EQ(Generation::limit,384u);
    EXPECT_THROW(Generation::admit(4096,0,384,1),std::out_of_range);
    const auto validate=[](size_t rows,KvMode mode=KvMode::gpu,
                           QsaPath path=QsaPath::pointer,Arithmetic math=Arithmetic::bf16) {
        return DecoderSession::validate(4096,math,mode,rows,true,path);
    };
    for(size_t n : {8,32,64,128,256,512,1024}) EXPECT_EQ(validate(n),4096);
    EXPECT_THROW(validate(0),std::invalid_argument);
    EXPECT_THROW(validate(1025),std::invalid_argument);
    EXPECT_THROW(validate(128,KvMode::gpu,QsaPath::normal),std::invalid_argument);
    EXPECT_THROW(validate(128,KvMode::gpu,QsaPath::pointer,Arithmetic::numpy),std::invalid_argument);
    for(auto mode : {KvMode::legacy,KvMode::gpu_int8,KvMode::ram,KvMode::ram_int8})
        EXPECT_THROW(validate(128,mode),std::invalid_argument);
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
