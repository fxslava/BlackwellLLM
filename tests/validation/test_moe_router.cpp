#include <gtest/gtest.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <vector>

#include "common/cuda_test_utils.h"
#include "kernels/moe_router.cuh"

namespace {

using blackwell::moe::kMaxRouterExperts;
using blackwell::moe::launch_router_topk;

struct Routes {
    std::vector<int> ids;
    std::vector<float> scores;
};

// Independent FP32 oracle. Rank logits directly to preserve order when distinct
// low-probability entries round to zero. A stable sort breaks ties by expert ID.
Routes reference(const float* row, int experts, int k) {
    std::vector<int> ids(experts);
    std::iota(ids.begin(), ids.end(), 0);
    std::stable_sort(ids.begin(), ids.end(), [row](int a, int b) { return row[a] > row[b]; });
    ids.resize(k);
    std::vector<float> probabilities(experts);
    const float peak = row[ids.front()];
    for (int e = 0; e < experts; ++e)
        probabilities[e] = std::exp(row[e] - peak);
    const float sum = std::accumulate(probabilities.begin(), probabilities.end(), 0.0f);
    std::vector<float> scores(k);
    for (int i = 0; i < k; ++i)
        scores[i] = probabilities[ids[i]] / sum;
    const float selected = std::accumulate(scores.begin(), scores.end(), 0.0f);
    for (float& score : scores)
        score /= selected;
    return {ids, scores};
}

TEST(MoeRouterCpu, StableTiesAndRenormalization) {
    // The unselected tied expert still contributes to the initial denominator.
    const float row[] = {0, 0, std::log(2.0f), 0};
    const auto routes = reference(row, 4, 3);
    EXPECT_EQ(routes.ids, (std::vector<int>{2, 0, 1}));
    EXPECT_NEAR(routes.scores[0], 0.5f, 1e-6f);
    EXPECT_NEAR(routes.scores[1], 0.25f, 1e-6f);
    EXPECT_NEAR(routes.scores[2], 0.25f, 1e-6f);
}

TEST(MoeRouterCpu, InvalidArgumentsRejectedBeforeLaunch) {
    float values[6]{};
    int ids[2]{};
    EXPECT_EQ(launch_router_topk(values, ids, values + 3, 2, 2, 1), cudaErrorInvalidValue);
    EXPECT_EQ(launch_router_topk(values, ids, reinterpret_cast<float*>(ids), 2, 2, 1),
              cudaErrorInvalidValue);
    float x = 0;
    int id = 0;
    EXPECT_EQ(launch_router_topk(nullptr, &id, &x, 1, 1, 1), cudaErrorInvalidValue);
    EXPECT_EQ(launch_router_topk(&x, nullptr, &x, 1, 1, 1), cudaErrorInvalidValue);
    EXPECT_EQ(launch_router_topk(&x, &id, nullptr, 1, 1, 1), cudaErrorInvalidValue);
    EXPECT_EQ(launch_router_topk(&x, &id, &x, 0, 1, 1), cudaErrorInvalidValue);
    EXPECT_EQ(launch_router_topk(&x, &id, &x, 1, 1, 0), cudaErrorInvalidValue);
    EXPECT_EQ(launch_router_topk(&x, &id, &x, 1, 5, 6), cudaErrorInvalidValue);
    EXPECT_EQ(launch_router_topk(&x, &id, &x, 1, kMaxRouterExperts + 1, 1), cudaErrorInvalidValue);
}

class MoeRouter : public test_utils::CudaTest {
protected:
    void compare(const std::vector<float>& logits, int experts, int k) {
        const int rows = static_cast<int>(logits.size() / experts);
        CudaVector<float> in(logits.size()), scores(rows * k);
        CudaVector<int> ids(rows * k);
        in.upload(logits);
        test_utils::poison(ids);
        test_utils::poison(scores);
        ASSERT_EQ(launch_router_topk(in, ids, scores, rows, experts, k), cudaSuccess);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        Routes got;
        ids.download(got.ids);
        scores.download(got.scores);
        for (int t = 0; t < rows; ++t) {
            SCOPED_TRACE(t);
            const auto expected = reference(logits.data() + t * experts, experts, k);
            float sum = 0.0f;
            for (int i = 0; i < k; ++i) {
                const int offset = t * k + i;
                ASSERT_EQ(got.ids[offset], expected.ids[i]);
                ASSERT_NEAR(got.scores[offset], expected.scores[i], 2e-6f);
                sum += got.scores[offset];
            }
            EXPECT_NEAR(sum, 1.0f, 5e-6f);
        }
    }
};

TEST_F(MoeRouter, SingleExpertAndUnderflow) {
    compare({7.0f}, 1, 1);
    compare({-9000, 10000, 8000, 9000}, 4, 3);
    compare({-7, 42, 42}, 3, 1);
}

TEST_F(MoeRouter, TiedBoundaryAcrossLanesAndChunks) {
    std::vector<float> logits(67, 1.0f);
    // ID 32 is in lane 0. The lower ID must win despite its larger lane number.
    logits[31] = logits[32] = logits[65] = 4.0f;
    compare(logits, 67, 2);
    compare(logits, 67, 67);
}

TEST_F(MoeRouter, DecodeAndPrefill) {
    for (int n : {1, 15, 16, 63, 64, 65})
        compare(test_utils::random_normal(n * 256, 998u + n, 3.0f), 256, 8);
    compare(test_utils::random_normal(257, 331u), 257, 9);
    compare(test_utils::random_normal(kMaxRouterExperts, 22u), kMaxRouterExperts, 8);
}

TEST_F(MoeRouter, NonFiniteRowsCannotProvideAnExpertIndex) {
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    CudaVector<float> logits(12), scores(8);
    CudaVector<int> ids(8);
    logits.upload({nan, 1, 2, 0, inf, 2, 1, 0, -inf, 1, 1, 1});
    ASSERT_EQ(launch_router_topk(logits, ids, scores, 4, 3, 2), cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    Routes got;
    ids.download(got.ids);
    scores.download(got.scores);
    EXPECT_EQ(got.ids, (std::vector<int>{-1, -1, -1, -1, -1, -1, 0, 1}));
    for (int i = 0; i < 6; ++i)
        EXPECT_EQ(got.scores[i], 0.0f);
    EXPECT_NEAR(got.scores[6], 0.5f, 1e-6f);
    EXPECT_NEAR(got.scores[7], 0.5f, 1e-6f);
}

} // namespace

#ifdef BLACKWELL_Q4_DRAFTS
#include "q4_offload.h"

namespace {
using Q4CudaRouter = test_utils::CudaTest;
TEST_F(Q4CudaRouter, ValidateEntireRowBeforeDispatchAndRecoverOnCancellation) {
    using blackwell::qwen4::ExclusiveExperts;
    ExclusiveExperts cache({3, 3, 16, 48, [](size_t, std::span<uint8_t> dst) {
        std::fill(dst.begin(), dst.end(), 0);
    }}, 1);
    CudaVector<float> logits(6), scores(4);
    CudaVector<int> ids(4);
    logits.upload({1, 1, 1, 0, std::numeric_limits<float>::infinity(), 2});
    ASSERT_EQ(launch_router_topk(logits, ids, scores, 2, 3, 2), cudaSuccess);
    Routes got;
    ids.download(got.ids);
    scores.download(got.scores);
    const std::span<const int> ranks(got.ids);
    const std::span<const float> weights(got.scores);
    std::vector<int> seen;
    auto consume = [&](int id, float score, const uint8_t* data) {
        EXPECT_NE(data, nullptr);
        EXPECT_NEAR(score, 0.5f, 1e-6f);
        seen.push_back(id);
    };
    EXPECT_THROW(cache.dispatch(0, ranks.last(2), weights.last(2), consume), std::invalid_argument);
    const int bad_tail[] = {0, -1};
    EXPECT_THROW(cache.dispatch(0, bad_tail, weights.first(2), consume), std::invalid_argument);
    EXPECT_TRUE(seen.empty());
    EXPECT_FALSE(cache.on_device(0, 0));
    auto cancel = [](int, float, const uint8_t*) { throw std::runtime_error("cancel"); };
    EXPECT_THROW(cache.dispatch(0, ranks.first(2), weights.first(2), cancel), std::runtime_error);
    cache.dispatch(0, ranks.first(2), weights.first(2), consume);
    EXPECT_EQ(seen, (std::vector<int>{0, 1}));
    EXPECT_TRUE(cache.on_device(0, 1));
}
} // namespace
#endif
