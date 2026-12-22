#ifdef BLACKWELL_Q4_DRAFTS
#include "common/cuda_test_utils.h"
#include "core/q4_cpu.h"
#include "core/q4_hybrid_cpu.h"
#include "kernels/q4_gemm.cuh"
#include "kernels/bf16_linear.cuh"
#include "kernels/moe_router.cuh"
#include "core/q4_wave16.h"

#include <array>
#include <cstring>
#include <limits>
#include <span>

namespace {
using namespace blackwell::qwen4;
using R = Nvfp4Record;
using Q4Wave16Cuda = test_utils::CudaStreamTest;
constexpr int testWidth = BankGroup::hidden, testRanks = BankGroup::capacity;

// Reproducible packed weights, nonuniform E4M3 local scales, and both
// identical and different gate/up activation scales. No checkpoint needed.
std::vector<uint8_t> make_records(int count) {
    std::vector<uint8_t> bytes(count * R::stride);
    std::mt19937 rng(1603);
    for (int i = 0; i < count; ++i) {
        auto* record = bytes.data() + i * R::stride;
        for (size_t j = 0; j < R::packed; ++j) record[j] = uint8_t(rng());
        for (size_t j = 0; j < R::scales; ++j) record[R::packed+j] = uint8_t(1 + rng()%56);
        float factors[6];
        for (int p = 0; p < 3; ++p) {
            factors[2*p] = .0011f * (1+p+i);
            factors[2*p+1] = .0043f * (3-p+i);
        }
        if (i%2) factors[4] = factors[2];
        std::memcpy(record + R::pair_offset(0), factors, sizeof(factors));
    }
    return bytes;
}

TEST(Q4Wave16Cpu, AdmissionErrorsAndDrain) {
    EXPECT_THROW(cpu::HybridTeam(0), std::invalid_argument);
    EXPECT_THROW(cpu::HybridTeam(65), std::invalid_argument);
    if (cpu::resolve(cpu::Isa::native) != cpu::Isa::native) {
        EXPECT_THROW(cpu::HybridTeam(1), std::runtime_error);
        GTEST_SKIP() << "Native AVX-512 unavailable";
    }
    auto bytes = make_records(1);
    auto input = test_utils::random_normal(testWidth, 169);
    std::vector<float> output(testWidth, 0.f);
    std::array<const uint8_t*,5> records{};
    records.fill(bytes.data());
    auto one = std::span(records).first(1);
    const auto expected = cpu::expert({bytes.data(), R::raw}, input, cpu::Isa::native);
    {
        cpu::HybridTeam team(3);
        EXPECT_TRUE(team.ready());
        EXPECT_THROW(team.wait(), std::logic_error);
        EXPECT_THROW(team.dispatch({},input.data(),output.data(),0), std::invalid_argument);
        EXPECT_THROW(team.dispatch(records,input.data(),output.data(),0), std::invalid_argument);
        EXPECT_THROW(team.dispatch(one,input.data(),output.data(),40), std::invalid_argument);
        EXPECT_THROW(team.dispatch(one,input.data(),output.data(),-1), std::invalid_argument);
        EXPECT_THROW(team.dispatch(one,nullptr,output.data(),0), std::invalid_argument);
        EXPECT_THROW(team.dispatch(one,input.data(),nullptr,0), std::invalid_argument);
        EXPECT_THROW(team.dispatch(one,input.data(),input.data(),0), std::invalid_argument);
        records[0] = nullptr;
        EXPECT_THROW(team.dispatch(one,input.data(),output.data(),0), std::invalid_argument);
        records[0] = bytes.data();
        team.dispatch(one,input.data(),output.data(),39);
        EXPECT_THROW(team.dispatch(one,input.data(),output.data(),0), std::logic_error);
        // Destructor must drain the accepted batch before releasing the rows.
    }
    EXPECT_EQ(0, std::memcmp(output.data(),expected.down.data(),testWidth*sizeof(float)));
}

TEST(Q4Wave16Cpu, FailedQuantizationAndBothProjectionPhasesCanRetry) {
    if (cpu::resolve(cpu::Isa::native) != cpu::Isa::native) GTEST_SKIP();
    auto bytes = make_records(3);
    auto input = test_utils::random_normal(testWidth, 160);
    std::array<const uint8_t*,3> records{bytes.data(),bytes.data()+R::stride,bytes.data()+2*R::stride};
    std::vector<float> output(3*testWidth);
    cpu::HybridTeam team(5);
    auto rejected = [&] {
        team.dispatch(records,input.data(),output.data(),17);
        EXPECT_THROW(team.wait(), std::invalid_argument);
        EXPECT_TRUE(team.ready());
        EXPECT_THROW(team.wait(), std::logic_error);
    };
    float saved = input.back();
    input.back() = std::numeric_limits<float>::infinity();
    rejected();
    input.back() = saved;
    for (size_t p : {1,2,0}) {
        auto& scale = bytes[R::stride + R::block_offset(p) + R::scales/3 - 1];
        const auto old = scale;
        scale = 0;
        rejected();
        scale = old;
    }
    team.dispatch(records,input.data(),output.data(),17);
    EXPECT_GE(team.wait(), 0.);
    for (size_t r = 0; r < records.size(); ++r) {
        const auto expected = cpu::expert({records[r], R::raw}, input, cpu::Isa::native);
        EXPECT_EQ(0, std::memcmp(output.data()+r*testWidth, expected.down.data(), testWidth*sizeof(float)));
    }
}

TEST_F(Q4Wave16Cuda, OneThroughFourRowsAndOrderedScatterMatchNativeGraphsBytewise) {
    if (cpu::resolve(cpu::Isa::native) != cpu::Isa::native) GTEST_SKIP();
    auto bytes = make_records(testRanks);
    auto input = test_utils::random_normal(testWidth, 164);
    CudaVector<uint8_t> records(bytes.size());
    CudaVector<float> x(testWidth), scales(testRanks*R::scales), restored(2*testRanks*testWidth), pair(2*testRanks*BankGroup::inner),
        down(testRanks*testWidth), routed(testWidth), scores(testRanks);
    CudaVector<int> flag(2);
    records.upload(bytes);
    x.upload(input);
    scores.upload({.375f,.25f,.125f,.09375f,.0625f,.046875f,.03125f,.015625f});
    ASSERT_EQ(cudaSuccess,cudaStreamSynchronize(nullptr));
    BankGroup g{};
    g.count=testRanks;
    g.input=x;
    g.scales=scales;
    g.restored=restored;
    g.gate_up=pair;
    g.down=down;
    g.invalid=flag;
    for (int i=0; i<testRanks; ++i) {
        auto& entry = g.experts[i];
        entry.record = records.d_ptr + i*R::stride;
        entry.end = i+1;
        std::memcpy(entry.factors,bytes.data()+i*R::stride+R::pair_offset(0),R::scalars);
    }
    std::array<int,testRanks> rank{5,0,6,2,7,3,1,4};
    NativeExpertGraphs native;
    ASSERT_EQ(cudaSuccess,native.initialize(stream));
    ASSERT_EQ(cudaSuccess,native.replay(g,255,true,rank.data(),scores,routed,stream));
    ASSERT_EQ(cudaSuccess,cudaStreamSynchronize(stream));
    std::vector<float> reference, expected;
    std::vector<int> status;
    flag.download(status);
    ASSERT_EQ(status[0],0);
    down.download(reference);
    routed.download(expected);
    ASSERT_TRUE(std::any_of(expected.begin(),expected.end(),[](float v){return v!=0.f;}));
    for (int workers : {1,3,5}) {
        SCOPED_TRACE(workers);
        std::vector<float> output(4*testWidth+2);
        cpu::HybridTeam team(workers);
        for (unsigned mask : {0x80u,0x21u,0x49u,0xaau,0x04u}) {
            SCOPED_TRACE(mask);
            auto gpu = g;
            std::vector<const uint8_t*> host;
            for (int i=0; i<testRanks; ++i) if (mask & (1u<<i)) {
                host.push_back(bytes.data()+i*R::stride);
                gpu.experts[i].record = nullptr;
            }
            std::fill(output.begin(),output.end(),-999.f);
            ASSERT_EQ(cudaSuccess,cudaMemsetAsync(down.d_ptr,0xff,testRanks*testWidth*sizeof(float),stream));
            ASSERT_EQ(cudaSuccess,cudaMemsetAsync(routed.d_ptr,0xff,testWidth*sizeof(float),stream));
            team.dispatch(host,input.data(),output.data()+1,0);
            ASSERT_EQ(cudaSuccess,native.replay(gpu,255u^mask,false,nullptr,nullptr,nullptr,stream));
            ASSERT_GE(team.wait(),0.);
            EXPECT_EQ(output[0],-999.f);
            EXPECT_EQ(output[1+host.size()*testWidth],-999.f);
            size_t r=0;
            for (int i=0; i<testRanks; ++i) if (mask & (1u<<i)) {
                const auto* row = output.data()+1+(r++)*testWidth;
                ASSERT_EQ(0,std::memcmp(reference.data()+i*testWidth,row,testWidth*sizeof(float))) << i;
                ASSERT_EQ(cudaSuccess,cudaMemcpyAsync(down.d_ptr+i*testWidth,row,testWidth*sizeof(float),
                                                       cudaMemcpyHostToDevice,stream));
            }
            ASSERT_EQ(cudaSuccess,native.replay(gpu,0,true,rank.data(),scores,routed,stream,flag.d_ptr+1));
            ASSERT_EQ(cudaSuccess,cudaStreamSynchronize(stream));
            flag.download(status);
            ASSERT_EQ(status[0],0);
            std::vector<float> actual;
            down.download(actual);
            ASSERT_EQ(0,std::memcmp(reference.data(),actual.data(),testRanks*testWidth*sizeof(float)));
            routed.download(actual);
            ASSERT_EQ(0,std::memcmp(expected.data(),actual.data(),testWidth*sizeof(float)));
        }
    }
}


TEST_F(Q4Wave16Cuda, CpuRankingIsStableAtTheCutoffAndRejectsNonfiniteRows) {
    std::vector<float> memory(5*testWidth+512);
    Wave16 wave(memory.data(),stream);
    std::fill_n(wave.logits,256,-1000.f);
    for (int id : {231,33,0,65,21,6,9,42,18}) wave.logits[id]=5.f;
    wave.logits[191]=6.f;
    wave.select(0);
    const std::array<int,8> expected{191,0,6,9,18,21,33,42};
    EXPECT_EQ(wave.ranked,expected);
    wave.logits[201]=std::numeric_limits<float>::quiet_NaN();
    EXPECT_THROW(wave.select(0),std::runtime_error);
    wave.logits[201]=-std::numeric_limits<float>::infinity();
    EXPECT_THROW(wave.select(0),std::runtime_error);
}

TEST_F(Q4Wave16Cuda, CpuWarpProjectionAndRankingMatchGpuOnIdenticalInputs) {
    if (cpu::resolve(cpu::Isa::native)!=cpu::Isa::native) GTEST_SKIP();
    std::vector<float> memory(5*testWidth+512);
    Wave16 wave(memory.data(),stream);
    const auto weights=test_utils::random_normal(256*testWidth,1604);
    for (float f:weights) wave.gate.push_back(uint16_t(std::bit_cast<uint32_t>(f)>>16));
    CudaVector<uint16_t> matrix(256*testWidth);
    CudaVector<float> x(testWidth),logits(256),scores(8);
    CudaVector<int> ids(8);
    matrix.upload(wave.gate);
    for (int seed=0;seed<8;++seed) {
        auto input=test_utils::random_normal(testWidth,seed+1605);
        std::copy(input.begin(),input.end(),wave.input);
        x.upload(input);
        ASSERT_EQ(cudaSuccess,cudaStreamSynchronize(nullptr));
        launch_bf16_gemv_batched(matrix.d_ptr,x,logits,256,testWidth,1,stream,true);
        ASSERT_EQ(cudaSuccess,blackwell::moe::launch_router_topk(logits,ids,scores,1,256,8,stream));
        wave.select(0);
        ASSERT_EQ(cudaSuccess,cudaStreamSynchronize(stream));
        std::vector<int> selected;
        std::vector<float> expected;
        ids.download(selected);
        logits.download(expected);
        ASSERT_EQ(0,std::memcmp(expected.data(),wave.logits,256*sizeof(float)));
        ASSERT_TRUE(std::equal(selected.begin(),selected.end(),wave.ranked.begin()));
    }
}

} // namespace
#endif
