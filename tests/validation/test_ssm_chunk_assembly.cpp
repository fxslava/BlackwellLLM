// The chunk-assembly stages of a linear-attention (GatedDeltaNet) prefill tile:
// the kernels step_linear_attention_chunk runs ONCE per layer to turn a batched
// in-projection into the token-major q/k/v/decay/beta arrays the chunked delta
// rule consumes. Until the per-token sweep was collapsed (P6,
// docs/PERF_QWEN35_HYBRID.md) every one of them ran once per token; none of them
// had any CTest coverage, batched or not — the depthwise conv's only test lived
// in tests/standalone/test_ssm_kernels.cu, which CTest does not run, and the
// split/normalize had none anywhere.
//
// Two bars, deliberately different:
//
//  * vs the SINGLE-TOKEN launcher, EXACT. Every batched kernel here is the same
//    arithmetic with a token index added, reducing in the same order, so the only
//    acceptable result is byte-for-byte equality with the sweep it replaced. A
//    tolerance would hide exactly the reassociation these tests exist to forbid.
//    (`*MatchesSingleTokenLoop`.)
//  * vs an FP64 reference, to tolerance. That pins the *shared* arithmetic — the
//    single-token kernels were never checked by CTest either, so "equals the
//    sweep" alone would be self-referential.
#include <gtest/gtest.h>
#include <cmath>
#include <cstring>
#include <random>
#include <vector>

#include <cuda_bf16.h>

#include "common/cuda_test_utils.h"
#include "common.h"
#include "kernels/bf16_linear.cuh"
#include "kernels/ssm_kernels.cuh"

namespace {

// Qwen3.5-9B linear-attention geometry (text_config.linear_*): 16 key heads,
// 32 value heads, key/value head dim 128, conv kernel width 4. conv_dim is the
// packed [q | k | v] width the in_proj_qkv emits.
constexpr int kKh = 16;
constexpr int kHh = 32;
constexpr int kHd = 128;
constexpr int kKw = 4;
constexpr int kConvDim = (2 * kKh + kHh) * kHd;   // 8192
constexpr int kHidden = 4096;                    // in_proj_a/b reduction width

std::vector<float> random_floats(size_t n, unsigned seed, float scale) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nrm(0.0f, 1.0f);
    std::vector<float> v(n);
    for (auto& e : v) e = nrm(rng) * scale;
    return v;
}

// Byte-for-byte equality of two float vectors. Reports the first divergent
// index, because "which token" and "which channel" is the whole diagnosis.
void expect_bitwise_equal(const std::vector<float>& got, const std::vector<float>& want,
                          const char* what) {
    ASSERT_EQ(got.size(), want.size()) << what;
    size_t bad = want.size();
    for (size_t i = 0; i < want.size(); ++i)
        if (std::memcmp(&got[i], &want[i], sizeof(float)) != 0) { bad = i; break; }
    EXPECT_EQ(bad, want.size())
        << what << ": first divergence at [" << bad << "] batched=" << got[bad]
        << " sweep=" << want[bad];
}

float rel_frobenius(const std::vector<float>& a, const std::vector<double>& b) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < b.size(); ++i) {
        const double d = (double)a[i] - b[i];
        num += d * d;
        den += b[i] * b[i];
    }
    return (float)std::sqrt(num / std::max(den, 1e-30));
}

// ----------------------------------------------------------------------------
// conv1d: chunk kernel vs a sweep of the single-step kernel over the same ring
// ----------------------------------------------------------------------------
struct ConvRun {
    std::vector<float> out;     // [N, conv_dim]
    std::vector<float> ring;    // [conv_dim, K-1] after the last token
};

ConvRun run_conv_sweep(const std::vector<float>& x, const std::vector<float>& w,
                       const std::vector<float>& ring0, int C, int K, int N) {
    CudaVector<float> dx(x.size()), dw(w.size()), dring(ring0.size()), dstep((size_t)C);
    dx.upload(x); dw.upload(w); dring.upload(ring0);
    ConvRun r;
    r.out.resize((size_t)N * C);
    std::vector<float> step((size_t)C);
    for (int t = 0; t < N; ++t) {
        blackwell::ssm::launch_causal_conv1d_update(dx.d_ptr + (size_t)t * C, dring, dw,
                                                    /*bias=*/nullptr, dstep, C, K,
                                                    /*silu=*/true);
        CUDA_CHECK(cudaGetLastError());
        dstep.download(step);
        std::memcpy(&r.out[(size_t)t * C], step.data(), (size_t)C * sizeof(float));
    }
    dring.download(r.ring);
    return r;
}

ConvRun run_conv_chunk(const std::vector<float>& x, const std::vector<float>& w,
                       const std::vector<float>& ring0, int C, int K, int N,
                       std::vector<float>* x_after = nullptr) {
    CudaVector<float> dx(x.size()), dw(w.size()), dring(ring0.size()), dout(x.size());
    dx.upload(x); dw.upload(w); dring.upload(ring0);
    test_utils::poison(dout);
    blackwell::ssm::launch_causal_conv1d_chunk(dx, dring, dw, /*bias=*/nullptr,
                                               dout, C, K, N, /*silu=*/true);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    ConvRun r;
    r.out.resize((size_t)N * C);
    dout.download(r.out);
    dring.download(r.ring);
    if (x_after) dx.download(*x_after);
    return r;
}

// FP64 ground truth for the depthwise causal conv + SiLU, over the same extended
// sequence the kernels see (ring history, then the chunk).
ConvRun conv_reference(const std::vector<float>& x, const std::vector<float>& w,
                       const std::vector<float>& ring0, int C, int K, int N) {
    ConvRun r;
    r.out.resize((size_t)N * C);
    r.ring = ring0;
    auto ext = [&](int c, int j) -> double {
        return (j < 0) ? (double)ring0[(size_t)c * (K - 1) + (K - 1 + j)]
                       : (double)x[(size_t)j * C + c];
    };
    for (int c = 0; c < C; ++c) {
        for (int t = 0; t < N; ++t) {
            double acc = 0.0;
            for (int j = 0; j < K; ++j)
                acc += (double)w[(size_t)c * K + j] * ext(c, t - (K - 1) + j);
            r.out[(size_t)t * C + c] = (float)(acc / (1.0 + std::exp(-acc)));
        }
        for (int j = 0; j < K - 1; ++j)
            r.ring[(size_t)c * (K - 1) + j] = (float)ext(c, N - (K - 1) + j);
    }
    return r;
}

void check_conv(int C, int K, int N, unsigned seed) {
    const auto x = random_floats((size_t)N * C, seed, 0.7f);
    const auto w = random_floats((size_t)C * K, seed ^ 0x51ed270bu, 0.4f);
    const auto ring0 = random_floats((size_t)C * (K - 1), seed ^ 0x2545f491u, 0.5f);

    const auto sweep = run_conv_sweep(x, w, ring0, C, K, N);
    const auto chunk = run_conv_chunk(x, w, ring0, C, K, N);
    expect_bitwise_equal(chunk.out, sweep.out, "conv outputs");
    expect_bitwise_equal(chunk.ring, sweep.ring, "conv ring carry");
}

// ----------------------------------------------------------------------------
// split / L2-normalize / GQA broadcast
// ----------------------------------------------------------------------------
std::vector<float> split_reference_double(const std::vector<float>& qkv, int t,
                                          int which /*0=q,1=k,2=v*/) {
    // Mirrors split_norm_broadcast_kernel: l2norm over the head's channels with
    // eps 1e-6, q additionally scaled by 1/sqrt(head_dim), v passed through.
    const int ratio = kHh / kKh;
    std::vector<float> out((size_t)kHh * kHd);
    const float* row = qkv.data() + (size_t)t * kConvDim;
    for (int h = 0; h < kHh; ++h) {
        const int kh = h / ratio;
        const float* src = (which == 0) ? row + (size_t)kh * kHd
                         : (which == 1) ? row + (size_t)kKh * kHd + (size_t)kh * kHd
                                        : row + (size_t)2 * kKh * kHd + (size_t)h * kHd;
        double n2 = 0.0;
        if (which != 2)
            for (int d = 0; d < kHd; ++d) n2 += (double)src[d] * src[d];
        const double inv = (which == 2) ? 1.0 : 1.0 / std::sqrt(n2 + 1e-6);
        const double post = (which == 0) ? inv / std::sqrt((double)kHd) : inv;
        for (int d = 0; d < kHd; ++d)
            out[(size_t)h * kHd + d] = (float)((double)src[d] * post);
    }
    return out;
}

}  // namespace

class SsmChunkAssemblyValidation : public test_utils::CudaTest {};

// ============================================================================
// launch_causal_conv1d_chunk
// ============================================================================

// The real geometry and the real tile: 8192 channels, width 4, 64 tokens. The
// ring must come out identical too — it is what the NEXT chunk sees.
TEST_F(SsmChunkAssemblyValidation, ConvChunkMatchesSingleTokenLoop) {
    check_conv(kConvDim, kKw, /*N=*/64, 4201);
}

// N < K-1: the carried ring is then still PART pre-chunk history, which is the
// one case where the chunk kernel's ring rewrite reads indices it also writes.
TEST_F(SsmChunkAssemblyValidation, ConvChunkShorterThanTheRingMatchesLoop) {
    for (int n : {1, 2, 3}) check_conv(kConvDim, kKw, n, 4202u + (unsigned)n);
}

// Ragged token counts, including one past the delta kernel's 64-token tile.
TEST_F(SsmChunkAssemblyValidation, ConvChunkRaggedTokenCountsMatchLoop) {
    for (int n : {7, 63, 65, 130}) check_conv(kConvDim, kKw, n, 4210u + (unsigned)n);
}

// Both extremes of kernel_width. K=2 leaves a one-element ring (the K-2 shift
// loop in the single-step kernel does not execute at all); K=8 is wider than
// anything shipped, and the chunk kernel carries no fixed-size window, so it
// must handle it.
TEST_F(SsmChunkAssemblyValidation, ConvChunkKernelWidthExtremesMatchLoop) {
    check_conv(/*C=*/2048, /*K=*/2, /*N=*/33, 4301);
    check_conv(/*C=*/2048, /*K=*/8, /*N=*/33, 4302);
}

// Channel count that is not a multiple of the 256-thread block.
TEST_F(SsmChunkAssemblyValidation, ConvChunkRaggedChannelCountMatchesLoop) {
    check_conv(/*C=*/1023, kKw, /*N=*/17, 4401);
}

// The aliasing contract, from the other side: d_x is read-only. Input t feeds
// outputs t..t+K-1, so the kernel cannot be made in-place by pointing d_out at
// d_x -- that silently corrupts the sliding window (it was tried; this test is
// what caught it). Pinning "x survives" is what keeps a future caller from
// re-deriving the wrong conclusion.
TEST_F(SsmChunkAssemblyValidation, ConvChunkLeavesItsInputUntouched) {
    const int C = 4096, N = 31;
    const auto x = random_floats((size_t)N * C, 4501, 0.7f);
    const auto w = random_floats((size_t)C * kKw, 4502, 0.4f);
    const auto ring0 = random_floats((size_t)C * (kKw - 1), 4503, 0.5f);
    std::vector<float> x_after;
    const auto r = run_conv_chunk(x, w, ring0, C, kKw, N, &x_after);
    expect_bitwise_equal(x_after, x, "conv input after the launch");
    // And it really did write every output slot: the buffer was poisoned with
    // 0xCC bytes first, which reads back as a large negative float, not a finite
    // SiLU output -- so a kernel that silently skipped rows fails here.
    for (float v : r.out) ASSERT_GT(v, -1e6f) << "poison left in the output";
}

// Against FP64, so the arithmetic the chunk kernel shares with the single-step
// one is pinned and not merely self-consistent. FP32 with a width-4 sum: ~1e-7.
TEST_F(SsmChunkAssemblyValidation, ConvChunkMatchesFp64Reference) {
    const int C = kConvDim, N = 64;
    const auto x = random_floats((size_t)N * C, 4601, 0.7f);
    const auto w = random_floats((size_t)C * kKw, 4602, 0.4f);
    const auto ring0 = random_floats((size_t)C * (kKw - 1), 4603, 0.5f);
    const auto got = run_conv_chunk(x, w, ring0, C, kKw, N);
    const auto ref = conv_reference(x, w, ring0, C, kKw, N);
    EXPECT_LE(test_utils::max_abs_error(got.out, ref.out), 1e-5f) << "conv outputs";
    // The ring is a verbatim copy of inputs, so this one must be exact.
    EXPECT_EQ(test_utils::max_abs_error(got.ring, ref.ring), 0.0f) << "conv ring carry";
}

// ============================================================================
// launch_ssm_split_norm_broadcast_batched
// ============================================================================

// The batched split must reproduce the per-token launcher exactly AND land
// token-major, which is what removed the three D2D scatters per token.
TEST_F(SsmChunkAssemblyValidation, SplitNormBatchedMatchesSingleTokenLoop) {
    for (int N : {1, 5, 64, 130}) {
        const auto qkv = random_floats((size_t)N * kConvDim, 4700u + (unsigned)N, 0.8f);
        const size_t row = (size_t)kHh * kHd;

        CudaVector<float> dqkv(qkv.size());
        dqkv.upload(qkv);

        // sweep: one launch per token into single-token buffers, copied out.
        std::vector<float> sq((size_t)N * row), sk(sq.size()), sv(sq.size());
        {
            CudaVector<float> q(row), k(row), v(row);
            std::vector<float> hq(row), hk(row), hv(row);
            for (int t = 0; t < N; ++t) {
                blackwell::ssm::launch_ssm_split_norm_broadcast(
                    dqkv.d_ptr + (size_t)t * kConvDim, q, k, v, kKh, kHh, kHd);
                CUDA_CHECK(cudaGetLastError());
                q.download(hq); k.download(hk); v.download(hv);
                std::memcpy(&sq[(size_t)t * row], hq.data(), row * sizeof(float));
                std::memcpy(&sk[(size_t)t * row], hk.data(), row * sizeof(float));
                std::memcpy(&sv[(size_t)t * row], hv.data(), row * sizeof(float));
            }
        }

        std::vector<float> bq((size_t)N * row), bk(bq.size()), bv(bq.size());
        {
            CudaVector<float> q(bq.size()), k(bq.size()), v(bq.size());
            blackwell::ssm::launch_ssm_split_norm_broadcast_batched(
                dqkv, q, k, v, kKh, kHh, kHd, N);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
            q.download(bq); k.download(bk); v.download(bv);
        }

        expect_bitwise_equal(bq, sq, "split q");
        expect_bitwise_equal(bk, sk, "split k");
        expect_bitwise_equal(bv, sv, "split v");
    }
}

// Against FP64: the L2 normalization, the 1/sqrt(head_dim) query scale and the
// GQA repeat-interleave (value head h <- key head h/ratio) are the parts a
// layout change could silently get wrong.
TEST_F(SsmChunkAssemblyValidation, SplitNormBatchedMatchesFp64Reference) {
    const int N = 9;
    const size_t row = (size_t)kHh * kHd;
    const auto qkv = random_floats((size_t)N * kConvDim, 4801, 0.8f);
    CudaVector<float> dqkv(qkv.size()), q((size_t)N * row), k((size_t)N * row), v((size_t)N * row);
    dqkv.upload(qkv);
    blackwell::ssm::launch_ssm_split_norm_broadcast_batched(dqkv, q, k, v, kKh, kHh, kHd, N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> hq, hk, hv;
    q.download(hq); k.download(hk); v.download(hv);

    for (int t = 0; t < N; ++t) {
        for (int which = 0; which < 3; ++which) {
            const auto ref = split_reference_double(qkv, t, which);
            const std::vector<float>& got = (which == 0) ? hq : (which == 1) ? hk : hv;
            float worst = 0.0f;
            for (size_t i = 0; i < row; ++i)
                worst = std::max(worst, std::abs(got[(size_t)t * row + i] - ref[i]));
            EXPECT_LE(worst, 1e-6f) << "token " << t << " component " << which;
        }
    }
}

// ============================================================================
// launch_bf16_gemv_batched  (in_proj_a / in_proj_b)
// ============================================================================

// The decay and write-strength projections feed a recurrence the golden dumps
// pin, so the token axis must not change a single bit of any row. This is the
// reason a batched GEMV was added instead of routing them through the existing
// TF32 launch_bf16_gemm_batched, which truncates the activation.
TEST_F(SsmChunkAssemblyValidation, Bf16GemvBatchedMatchesSingleTokenLoop) {
    for (int N : {1, 3, 64}) {
        const size_t M = kHh, K = kHidden;
        const auto wf = random_floats(M * K, 4900u + (unsigned)N, 0.05f);
        std::vector<__nv_bfloat16> w(M * K);
        for (size_t i = 0; i < w.size(); ++i) w[i] = __float2bfloat16(wf[i]);
        const auto x = random_floats((size_t)N * K, 4950u + (unsigned)N, 1.0f);

        CudaVector<__nv_bfloat16> dw(w.size());
        CudaVector<float> dx(x.size());
        dw.upload(w); dx.upload(x);

        std::vector<float> sweep((size_t)N * M);
        {
            CudaVector<float> y(M);
            std::vector<float> hy(M);
            for (int t = 0; t < N; ++t) {
                launch_bf16_gemv_kernel(dw.d_ptr, dx.d_ptr + (size_t)t * K, y, M, K);
                CUDA_CHECK(cudaGetLastError());
                y.download(hy);
                std::memcpy(&sweep[(size_t)t * M], hy.data(), M * sizeof(float));
            }
        }

        std::vector<float> batched((size_t)N * M);
        {
            CudaVector<float> y((size_t)N * M);
            launch_bf16_gemv_batched(dw.d_ptr, dx, y, M, K, (size_t)N);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
            y.download(batched);
        }
        expect_bitwise_equal(batched, sweep, "bf16 batched GEMV");
    }
}

// Output count that is not a multiple of a warp-per-row block, so the tail warps
// of grid.x are masked off on every token row, not just the first.
TEST_F(SsmChunkAssemblyValidation, Bf16GemvBatchedRaggedOutputMatchesLoop) {
    const size_t M = 37, K = 519;
    const int N = 11;
    const auto wf = random_floats(M * K, 5001, 0.05f);
    std::vector<__nv_bfloat16> w(M * K);
    for (size_t i = 0; i < w.size(); ++i) w[i] = __float2bfloat16(wf[i]);
    const auto x = random_floats((size_t)N * K, 5002, 1.0f);

    CudaVector<__nv_bfloat16> dw(w.size());
    CudaVector<float> dx(x.size()), dy((size_t)N * M), dy1(M);
    dw.upload(w); dx.upload(x);

    launch_bf16_gemv_batched(dw.d_ptr, dx, dy, M, K, (size_t)N);
    CUDA_CHECK(cudaGetLastError());
    std::vector<float> batched, hy(M), sweep((size_t)N * M);
    dy.download(batched);
    for (int t = 0; t < N; ++t) {
        launch_bf16_gemv_kernel(dw.d_ptr, dx.d_ptr + (size_t)t * K, dy1, M, K);
        CUDA_CHECK(cudaGetLastError());
        dy1.download(hy);
        std::memcpy(&sweep[(size_t)t * M], hy.data(), M * sizeof(float));
    }
    expect_bitwise_equal(batched, sweep, "ragged bf16 batched GEMV");
}

// ============================================================================
// launch_gated_delta_logdecay (token-batched)
// ============================================================================

// Elementwise in (token, head) with per-head dt_bias/A_log, so one wide launch
// must equal N narrow ones bit for bit — and the per-head parameters must still
// be indexed by head, not by the flat element.
TEST_F(SsmChunkAssemblyValidation, LogDecayBatchedMatchesSingleTokenLoop) {
    const int N = 64;
    const auto a_raw = random_floats((size_t)N * kHh, 5101, 1.0f);
    const auto dt_bias = random_floats(kHh, 5102, 0.5f);
    const auto A_log = random_floats(kHh, 5103, 0.5f);

    CudaVector<float> da(a_raw.size()), ddt(dt_bias.size()), dA(A_log.size());
    CudaVector<float> dwide(a_raw.size()), dnarrow(kHh);
    da.upload(a_raw); ddt.upload(dt_bias); dA.upload(A_log);

    blackwell::ssm::launch_gated_delta_logdecay(da, ddt, dA, dwide, kHh, N);
    CUDA_CHECK(cudaGetLastError());
    std::vector<float> wide, narrow(kHh), sweep((size_t)N * kHh);
    dwide.download(wide);
    for (int t = 0; t < N; ++t) {
        blackwell::ssm::launch_gated_delta_logdecay(da.d_ptr + (size_t)t * kHh, ddt, dA,
                                                    dnarrow, kHh);
        CUDA_CHECK(cudaGetLastError());
        dnarrow.download(narrow);
        std::memcpy(&sweep[(size_t)t * kHh], narrow.data(), kHh * sizeof(float));
    }
    expect_bitwise_equal(wide, sweep, "batched log-decay");

    // And the sign contract the chunk kernel's cumulative sum depends on.
    for (float v : wide) EXPECT_LE(v, 0.0f) << "log-decay must be <= 0";
}

// sigmoid_inplace is already elementwise over n, so the chunk path just passes
// N*H instead of H. Pin that it is width-agnostic, since beta feeds the
// recurrence and a stride bug here would be a silent quality regression.
TEST_F(SsmChunkAssemblyValidation, SigmoidInplaceIsWidthAgnostic) {
    const int N = 64;
    const auto x = random_floats((size_t)N * kHh, 5201, 2.0f);
    CudaVector<float> dwide(x.size()), dnarrow(kHh);
    dwide.upload(x);
    blackwell::ssm::launch_sigmoid_inplace(dwide, N * kHh);
    CUDA_CHECK(cudaGetLastError());
    std::vector<float> wide, narrow(kHh), sweep((size_t)N * kHh);
    dwide.download(wide);
    for (int t = 0; t < N; ++t) {
        std::vector<float> row(x.begin() + (size_t)t * kHh, x.begin() + (size_t)(t + 1) * kHh);
        dnarrow.upload(row);
        blackwell::ssm::launch_sigmoid_inplace(dnarrow, kHh);
        CUDA_CHECK(cudaGetLastError());
        dnarrow.download(narrow);
        std::memcpy(&sweep[(size_t)t * kHh], narrow.data(), kHh * sizeof(float));
    }
    expect_bitwise_equal(wide, sweep, "wide sigmoid");
    for (float v : wide) { EXPECT_GT(v, 0.0f); EXPECT_LT(v, 1.0f); }
}
