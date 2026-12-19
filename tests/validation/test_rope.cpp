// Fused RoPE + KV-cache append vs the CPU reference (Hugging Face
// rotate_half convention, see rope.cu): Q rotated in place, rotated K and
// untouched V written into the position's cache slots, and the rest of the
// cache left intact.
#include <gtest/gtest.h>
#include <vector>

#include "common/cuda_test_utils.h"
#include "common/cpu_reference.h"
#include "kernels/rope.cuh"

namespace {

class RopeValidation : public test_utils::CudaTest {};

void expect_rope_matches_reference(size_t q_heads, size_t kv_heads,
                                   size_t head_dim, size_t max_seq_len,
                                   int pos, float theta, unsigned seed) {
    const std::vector<float> h_Q =
        test_utils::random_uniform(q_heads * head_dim, seed, -1.0f, 1.0f);
    const std::vector<float> h_K =
        test_utils::random_uniform(kv_heads * head_dim, seed + 1, -1.0f, 1.0f);
    const std::vector<float> h_V =
        test_utils::random_uniform(kv_heads * head_dim, seed + 2, -1.0f, 1.0f);
    std::vector<float> h_K_cache(kv_heads * max_seq_len * head_dim, 0.0f);
    std::vector<float> h_V_cache(kv_heads * max_seq_len * head_dim, 0.0f);

    std::vector<float> ref_Q = h_Q;
    std::vector<float> ref_K = h_K;
    std::vector<float> ref_K_cache = h_K_cache;
    std::vector<float> ref_V_cache = h_V_cache;
    cpu_fused_rope_kv_append(ref_Q.data(), ref_K.data(), h_V.data(),
                             ref_K_cache.data(), ref_V_cache.data(),
                             pos, q_heads, kv_heads, head_dim, max_seq_len, theta);

    CudaVector<float> d_Q(h_Q.size());             d_Q.upload(h_Q);
    CudaVector<float> d_K(h_K.size());             d_K.upload(h_K);
    CudaVector<float> d_V(h_V.size());             d_V.upload(h_V);
    CudaVector<float> d_K_cache(h_K_cache.size()); d_K_cache.upload(h_K_cache);
    CudaVector<float> d_V_cache(h_V_cache.size()); d_V_cache.upload(h_V_cache);

    launch_fused_rope_kv_kernel(d_Q, d_K, d_V, d_K_cache, d_V_cache,
                                pos, q_heads, kv_heads, head_dim, max_seq_len, theta);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> gpu_Q(h_Q.size());
    std::vector<float> gpu_K_cache(h_K_cache.size());
    std::vector<float> gpu_V_cache(h_V_cache.size());
    d_Q.download(gpu_Q);
    d_K_cache.download(gpu_K_cache);
    d_V_cache.download(gpu_V_cache);

    // 5e-4: the device computes theta^(-2k/d) with fast-math powf, whose
    // relative error propagates into the rotation angle (up to pos * freq).
    test_utils::expect_allclose(ref_Q, gpu_Q, 5e-4f, "rotated Q");
    // The full-cache comparison also proves the kernel wrote only the slot at
    // `pos`: every other entry must still be the zero it started as.
    test_utils::expect_allclose(ref_K_cache, gpu_K_cache, 5e-4f, "K cache");
    test_utils::expect_allclose(ref_V_cache, gpu_V_cache, 5e-4f, "V cache");
}

}  // namespace

TEST_F(RopeValidation, LlamaHeadsMidPosition) {
    expect_rope_matches_reference(/*q_heads=*/32, /*kv_heads=*/8, /*head_dim=*/128,
                                  /*max_seq_len=*/100, /*pos=*/42,
                                  /*theta=*/500000.0f, /*seed=*/81);
}

TEST_F(RopeValidation, QwenHeadsMidPosition) {
    // Qwen2.5 uses rope_theta=1e6 and a 28/4 GQA head split.
    expect_rope_matches_reference(28, 4, 128, 100, 42, 1000000.0f, 82);
}

// pos=0 means every rotation angle is zero: Q/K must pass through unchanged.
TEST_F(RopeValidation, PositionZeroIsIdentityRotation) {
    expect_rope_matches_reference(32, 8, 128, 16, 0, 500000.0f, 83);
}

#ifdef BLACKWELL_Q4_DRAFTS
// (c5858c5, q4-synthetic-v1)
#include "kernels/q4_indexer.cuh"
#include <climits>

namespace {
using namespace blackwell::qwen4;
using Q4CudaRope = test_utils::CudaTest;

TEST(Q4CpuRope, RejectsMalformedSubspacesAndPositionOverflow) {
    float x[32];
    for (int r : {0, 3, 10})
        EXPECT_EQ(launch_partial_rope({x,32},0,2,2,8,r,10000.f), cudaErrorInvalidValue);
    EXPECT_EQ(launch_partial_rope({x,32},INT_MAX,2,2,8,4,10000.f), cudaErrorInvalidValue);
    EXPECT_EQ(launch_partial_rope({x,31},0,2,2,8,4,10000.f), cudaErrorInvalidValue);
    auto* unaligned = reinterpret_cast<float*>(reinterpret_cast<char*>(x) + 1);
    EXPECT_EQ(launch_partial_rope({unaligned,32},0,2,2,8,4,10000.f), cudaErrorInvalidValue);
}

TEST_F(Q4CudaRope, SplitPositionsAndUntouchedSuffix) {
    constexpr size_t row = 2 * 256, n = 2 * row;
    const auto input = test_utils::random_uniform(n, 177);
    CudaVector<float> batch(n), split(n);
    batch.upload(input);
    split.upload(input);
    ASSERT_EQ(launch_partial_rope({batch.d_ptr,n},0,2,2,256,64,1e7f), cudaSuccess);
    for (int pos = 0; pos < 2; ++pos)
        ASSERT_EQ(launch_partial_rope({split.d_ptr + pos*row,row},pos,1,2,256,64,1e7f), cudaSuccess);
    std::vector<float> a, b;
    batch.download(a);
    split.download(b);
    ASSERT_EQ(a,b);
    EXPECT_NE(a[row], input[row]);
    for (size_t i = 0; i < n; ++i)
        if (i < row || i % 256 >= 64) EXPECT_EQ(a[i], input[i]);
}

TEST_F(Q4CudaRope, NativeHeadAndRoundedProbabilities) {
    CudaVector<float> head(512);
    CudaVector<__nv_bfloat16> norm(256);
    head.upload(std::vector<float>(512, 1.f));
    norm.upload(std::vector<__nv_bfloat16>(256, __float2bfloat16(0.f)));
    EXPECT_EQ(launch_native_qk({head.d_ptr,511},{norm.d_ptr,256},2,1,nullptr), cudaErrorInvalidValue);
    ASSERT_EQ(launch_native_qk({head.d_ptr,512},{norm.d_ptr,256},2,1,nullptr), cudaSuccess);
    std::vector<float> data;
    head.download(data);
    for (size_t h : {0u, 256u}) {
        EXPECT_EQ(data[h], -.30078125f); // rounded cos(1) - rounded sin(1)
        EXPECT_EQ(data[h+32], 1.375f);
        EXPECT_EQ(data[h+64], 1.f);
    }

    CudaVector<float> q(4096), k(2048), v(2048), gate(4096), out(4096);
    CudaVector<int> ids(2051);
    q.upload(std::vector<float>(4096, 0.f));
    k.upload(std::vector<float>(2048, 0.f));
    gate.upload(std::vector<float>(4096, 0.f));
    std::vector<float> values(2048, 2.f);
    std::fill_n(values.begin(), 512, 1.f);
    std::fill_n(values.begin()+1536, 512, 1000.f);
    v.upload(values);
    std::vector<int> selected(2051, -1);
    selected[2048] = 0;
    selected[2049] = 1;
    selected[2050] = 2;
    ids.upload(selected);
    SelectedAttention op{2,1,4,{q.d_ptr,4096},{k.d_ptr,2048},{v.d_ptr,2048},
        {ids.d_ptr,2051},{out.d_ptr,4096}};
    EXPECT_EQ(launch_selected_attention(op,nullptr,{out.d_ptr,4096}), cudaErrorInvalidValue);
    ASSERT_EQ(launch_selected_attention(op,nullptr,{gate.d_ptr,4096}), cudaSuccess);
    out.download(data);
    // BF16(1/3) = 0.333984375. Rounding only after V would give 0.83203125.
    EXPECT_EQ(data, std::vector<float>(4096, .8359375f));
}
} // namespace
#endif
