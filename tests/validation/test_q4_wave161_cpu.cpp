#ifdef BLACKWELL_Q4_DRAFTS
#include "core/q4_integer.h"
#include "core/q4_gemv.h"
#include "core/q4_record.h"
#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace {
using namespace blackwell::qwen4;
using R = Nvfp4Record;

struct IntegerRecord {
    std::vector<uint8_t> weights = std::vector<uint8_t>(R::raw);
    std::array<float,2048> input{};
    std::array<const uint8_t*,8> records{};
    std::vector<float> output = std::vector<float>(8*2048);

    // Every 16-way weight block has scale 1. Gate and up see
    // 1024 pairs of 6*0.5 + (-1)*(-0.5), normalized to one.
    // Down takes the negated mean of identical products.
    IntegerRecord() {
        std::fill_n(weights.data(),R::packed/3,0xaa);
        std::fill_n(weights.data()+R::packed/3,R::packed/3*2,0xa7);
        std::fill_n(weights.data()+R::packed,R::scales,56);
        const float scalars[]{1.f,1.f/512,1.f,1.f/3584,1.f,1.f/3584};
        std::memcpy(weights.data()+R::pair_offset(0),scalars,sizeof(scalars));
        for (size_t i=0; i<input.size(); ++i) input[i]=i%2 ? -.5f : .5f;
        records.fill(weights.data());
    }
};

TEST(Q4Wave161Cpu, InlineParkedAndSpinnerPreserveAllRows) {
    if (cpu::resolve()==cpu::Isa::scalar) GTEST_SKIP();
    IntegerRecord data;
    for (size_t workers: {0u,2u,3u}) {
        cpu::IntegerTeam team(workers,false,workers==3,workers ? "auto" : "avx2");
        for (size_t n: {1u,3u,8u}) {
            team.dispatch(std::span(data.records).first(n),data.input.data(),data.output.data(),39);
            EXPECT_GE(team.wait(),0.);
            EXPECT_TRUE(team.ready());
            EXPECT_GE(team.timing().total_us,team.timing().execute_us);
            const float expected=-1.f/(1.f+std::exp(-1.f));
            EXPECT_TRUE(std::all_of(data.output.begin(),data.output.begin()+2048*n,
                [expected](float v) { return std::abs(v-expected)<1.e-5f; }));
        }
    }
}

TEST(Q4Wave161Cpu, InvalidScalesAndNonfiniteActivationsRecover) {
    if (cpu::resolve()==cpu::Isa::scalar) GTEST_SKIP();
    IntegerRecord data;
    cpu::IntegerTeam team(3,false,true,"auto");
    auto one=std::span(data.records).first(1);
    auto issue=[&] { team.dispatch(one,data.input.data(),data.output.data(),0); };
    EXPECT_THROW(team.wait(),std::logic_error);
    EXPECT_THROW(team.dispatch(one,data.input.data(),data.input.data(),0),std::invalid_argument);
    for (size_t p=0; p<3; ++p) {
        auto& scale=data.weights[R::block_offset(p)+R::scales/3-1];
        for (auto bad: {0,127,255}) {
            scale=uint8_t(bad);
            issue();
            EXPECT_THROW(issue(),std::logic_error);
            EXPECT_THROW(team.wait(),std::invalid_argument);
            EXPECT_TRUE(team.ready());
        }
        scale=56;
    }
    data.input[0]=std::numeric_limits<float>::quiet_NaN();
    issue();
    EXPECT_THROW(team.wait(),std::invalid_argument);
    data.input.fill(0.f);
    issue();
    EXPECT_GE(team.wait(),0.);
    EXPECT_TRUE(std::all_of(data.output.begin(),data.output.begin()+2048,[](float v){return v==0.f;}));
}
} // namespace
#endif
