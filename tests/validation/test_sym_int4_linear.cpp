// Symmetric INT4 (compressed-tensors "pack-quantized") linear projections: the
// batch=1 GEMV and the num_tokens > 1 Tensor-Core GEMM, both checked against an
// FP64-accumulated CPU reference over the same dequantized weights, and against
// each other.
//
// Until now this format's only test lived in tests/standalone/, which CTest does
// not run, so the kernel the Qwen3.5 checkpoint depends on had no automated
// coverage at all. Shapes mirror the real projections (hidden 4096, linear-attn
// in_proj_qkv 8192, MLP 12288, group_size 32).
//
// Convention under test (see sym_int4_linear.cuh): weight_packed is int32
// [M, K/8] holding 8 signed nibbles along the INPUT dim, element t at bits
// [4t, 4t+4), the signed value q in [-8,7] stored as the UNSIGNED nibble q+8;
// weight_scale is bf16 [M, K/group_size]. A sign-convention or layout bug lands
// the relative error near 1.0, not near a tolerance.
#include <gtest/gtest.h>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>
#include <cuda_bf16.h>

#include "common/cuda_test_utils.h"
#include "common.h"
#include "kernels/sym_int4_linear.cuh"

namespace {

// Relative Frobenius-norm error ||a-b|| / ||b|| — the GEMM correctness metric,
// robust to the near-zero cancellation outputs that inflate a per-element
// relative error under reduced-precision Tensor Cores (same metric as
// test_batched_gemm.cpp / test_awq_linear.cpp).
float rel_frobenius(const std::vector<float>& a, const std::vector<double>& b) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < b.size(); ++i) {
        const double d = (double)a[i] - b[i];
        num += d * d;
        den += b[i] * b[i];
    }
    return (float)std::sqrt(num / std::max(den, 1e-30));
}

// A multi-row symmetric-int4 problem in compressed-tensors packing, with an FP64
// reference computed from the SAME dequantized values the kernels will see (so
// the comparison isolates the kernel, not the quantizer).
struct SymInt4Problem {
    int M, K, gs, T;
    std::vector<int32_t> packed;          // [M, K/8]
    std::vector<__nv_bfloat16> scales;    // [M, K/gs]
    std::vector<float> x;                 // [T, K]
    std::vector<double> ref;              // [T, M]
};

SymInt4Problem make_problem(int M, int K, int gs, int T, unsigned seed) {
    SymInt4Problem p{M, K, gs, T, {}, {}, {}, {}};
    const int words = K / 8, groups = K / gs;

    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> nib(0, 15);
    std::normal_distribution<float> nrm(0.0f, 1.0f);

    p.packed.resize((size_t)M * words);
    for (auto& w : p.packed) {
        uint32_t v = 0;
        for (int t = 0; t < 8; ++t) v |= ((uint32_t)nib(rng) & 0xFu) << (4 * t);
        w = (int32_t)v;
    }
    p.scales.resize((size_t)M * groups);
    for (auto& s : p.scales) s = __float2bfloat16(nrm(rng) * 0.02f);
    p.x.resize((size_t)T * K);
    for (auto& v : p.x) v = nrm(rng);

    p.ref.assign((size_t)T * M, 0.0);
    for (int t = 0; t < T; ++t) {
        const float* xrow = p.x.data() + (size_t)t * K;
        for (int m = 0; m < M; ++m) {
            double acc = 0.0;
            for (int w = 0; w < words; ++w) {
                const uint32_t word = (uint32_t)p.packed[(size_t)m * words + w];
                for (int j = 0; j < 8; ++j) {
                    const int q  = (int)((word >> (4 * j)) & 0xFu) - 8;
                    const int ki = w * 8 + j;
                    acc += (double)xrow[ki] * (double)q *
                           (double)__bfloat162float(p.scales[(size_t)m * groups + ki / gs]);
                }
            }
            p.ref[(size_t)t * M + m] = acc;
        }
    }
    return p;
}

// Device-side problem, uploaded once and reused by every launch in a test.
struct DeviceProblem {
    CudaVector<int32_t> packed;
    CudaVector<__nv_bfloat16> scales;
    CudaVector<float> x, y;

    explicit DeviceProblem(const SymInt4Problem& p)
        : packed(p.packed.size()), scales(p.scales.size()),
          x(p.x.size()), y((size_t)p.T * p.M) {
        packed.upload(p.packed);
        scales.upload(p.scales);
        x.upload(p.x);
    }
};

std::vector<float> download(CudaVector<float>& y, size_t n) {
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> out(n);
    y.download(out);
    return out;
}

std::vector<float> run_batched(const SymInt4Problem& p) {
    DeviceProblem d(p);
    launch_batched_sym_int4_gemm(d.packed, d.scales, d.x, d.y, p.M, p.K, p.gs, p.T);
    return download(d.y, (size_t)p.T * p.M);
}

// The GEMV swept over the T rows — what prefill did before the batched kernel,
// and still the batch=1 decode path.
std::vector<float> run_gemv_sweep(const SymInt4Problem& p) {
    DeviceProblem d(p);
    for (int t = 0; t < p.T; ++t)
        launch_sym_int4_gemv(d.packed, d.scales,
                             (const float*)d.x + (size_t)t * p.K,
                             (float*)d.y + (size_t)t * p.M, p.M, p.K, p.gs);
    return download(d.y, (size_t)p.T * p.M);
}

}  // namespace

class SymInt4Validation : public test_utils::CudaTest {};

// The FP32 warp-per-row GEMV is near-exact: a 32-way tree reduction over bf16
// scales and 4-bit weights. Anything above this is a bug, not rounding.
constexpr float kGemvTol = 1e-5f;

// TF32 Tensor-Core bound for the batched path: ~10 mantissa bits into the
// multiply, FP32 accumulate. The dequantized WEIGHT is exact in TF32 (a 4-bit
// integer times a bf16 scale needs 11 mantissa bits and TF32 holds 11), so this
// is the activation truncation alone — measured ~2e-4 on these shapes. The bar
// matches the house tolerance for the other Tensor-Core paths
// (kAwqBatchTol / kTf32Tol, 5e-3..6e-3).
constexpr float kBatchedTol = 6e-3f;

// ---------------------------------------------------------------------------
// The batch=1 GEMV — the decode path, and the reference the batched kernel is
// judged against. No CTest covered this before.
// ---------------------------------------------------------------------------
TEST_F(SymInt4Validation, GemvMatchesReferenceOnRealShapes) {
    struct { int M, K; const char* what; } shapes[] = {
        {8192,  4096,  "linear-attn in_proj_qkv"},
        {4096,  4096,  "out_proj / o_proj"},
        {1024,  4096,  "full-attn k/v_proj"},
        {12288, 4096,  "mlp gate/up_proj"},
        {4096,  12288, "mlp down_proj"},
    };
    for (const auto& s : shapes) {
        const auto p = make_problem(s.M, s.K, /*gs=*/32, /*T=*/1, 101u + (unsigned)s.M);
        const float rel = rel_frobenius(run_gemv_sweep(p), p.ref);
        EXPECT_LE(rel, kGemvTol) << s.what << " (" << s.M << "x" << s.K
                                 << ") rel_frobenius=" << rel;
    }
}

// Group sizes other than this checkpoint's 32, including one that does NOT
// divide an int32 word (gs=4) and so takes the kernel's per-element scale path.
TEST_F(SymInt4Validation, GemvHandlesEveryGroupSize) {
    for (const int gs : {4, 8, 16, 32, 64, 128}) {
        const auto p = make_problem(/*M=*/256, /*K=*/512, gs, /*T=*/1, 202u + (unsigned)gs);
        const float rel = rel_frobenius(run_gemv_sweep(p), p.ref);
        EXPECT_LE(rel, kGemvTol) << "group_size=" << gs << " rel_frobenius=" << rel;
    }
}

// ---------------------------------------------------------------------------
// The batched Tensor-Core GEMM.
// ---------------------------------------------------------------------------
TEST_F(SymInt4Validation, BatchedMatchesReferenceOnRealShapes) {
    struct { int M, K; } shapes[] = {
        {8192, 4096}, {4096, 4096}, {1024, 4096}, {12288, 4096}, {4096, 12288},
    };
    for (const auto& s : shapes) {
        const auto p = make_problem(s.M, s.K, /*gs=*/32, /*T=*/64, 303u + (unsigned)s.M);
        const float rel = rel_frobenius(run_batched(p), p.ref);
        EXPECT_LE(rel, kBatchedTol) << s.M << "x" << s.K << " rel_frobenius=" << rel;
    }
}

// Token counts across the 64-row block: a partial tile, a full one, and one that
// spills into a second block — the zero-padded edges of the staging tiles.
TEST_F(SymInt4Validation, BatchedRaggedTokenCounts) {
    for (const int T : {1, 2, 17, 63, 64, 65, 130}) {
        const auto p = make_problem(/*M=*/512, /*K=*/1024, /*gs=*/32, T, 404u + (unsigned)T);
        const float rel = rel_frobenius(run_batched(p), p.ref);
        EXPECT_LE(rel, kBatchedTol) << "T=" << T << " rel_frobenius=" << rel;
    }
}

// M and K off the 64/32 tile boundaries, so every staging edge is padded.
TEST_F(SymInt4Validation, BatchedRaggedOutputAndReduction) {
    const auto p = make_problem(/*M=*/70, /*K=*/320, /*gs=*/32, /*T=*/9, 505);
    const float rel = rel_frobenius(run_batched(p), p.ref);
    EXPECT_LE(rel, kBatchedTol) << "rel_frobenius=" << rel;
}

TEST_F(SymInt4Validation, BatchedHandlesEveryGroupSize) {
    for (const int gs : {4, 8, 16, 32, 64, 128}) {
        const auto p = make_problem(/*M=*/256, /*K=*/512, gs, /*T=*/64, 606u + (unsigned)gs);
        const float rel = rel_frobenius(run_batched(p), p.ref);
        EXPECT_LE(rel, kBatchedTol) << "group_size=" << gs << " rel_frobenius=" << rel;
    }
}

// The parity this suite requires of every batched kernel: the batched path over
// T distinct rows reproduces the batch=1 GEMV run on each row. Compared row by
// row so a tile/stride bug that only misplaces SOME rows cannot average out.
TEST_F(SymInt4Validation, BatchedAgreesWithGemvRowByRow) {
    const int M = 1024, K = 4096, T = 70;   // T spans two 64-row blocks
    const auto p = make_problem(M, K, /*gs=*/32, T, 707);
    const std::vector<float> batched = run_batched(p);
    const std::vector<float> swept   = run_gemv_sweep(p);

    for (int t = 0; t < T; ++t) {
        std::vector<double> row_ref(p.ref.begin() + (size_t)t * M,
                                    p.ref.begin() + (size_t)(t + 1) * M);
        std::vector<float> brow(batched.begin() + (size_t)t * M,
                                batched.begin() + (size_t)(t + 1) * M);
        std::vector<float> grow(swept.begin() + (size_t)t * M,
                                swept.begin() + (size_t)(t + 1) * M);
        EXPECT_LE(rel_frobenius(brow, row_ref), kBatchedTol) << "batched row " << t;
        EXPECT_LE(rel_frobenius(grow, row_ref), kGemvTol) << "GEMV row " << t;
    }
}

// The residual variants accumulate (+=) instead of overwriting: two applications
// on top of a zeroed buffer must land on 2x the reference, for both the GEMV and
// the batched kernel. This is the o_proj / down_proj contract.
TEST_F(SymInt4Validation, ResidualVariantsAccumulateInPlace) {
    const int M = 512, K = 1024, T = 64;
    const auto p = make_problem(M, K, /*gs=*/32, T, 808);
    std::vector<double> twice(p.ref.size());
    for (size_t i = 0; i < p.ref.size(); ++i) twice[i] = 2.0 * p.ref[i];

    {
        DeviceProblem d(p);
        CUDA_CHECK(cudaMemset(d.y, 0, (size_t)T * M * sizeof(float)));
        launch_batched_sym_int4_gemm_residual(d.packed, d.scales, d.x, d.y, M, K, p.gs, T);
        launch_batched_sym_int4_gemm_residual(d.packed, d.scales, d.x, d.y, M, K, p.gs, T);
        const float rel = rel_frobenius(download(d.y, (size_t)T * M), twice);
        EXPECT_LE(rel, kBatchedTol) << "batched residual rel_frobenius=" << rel;
    }
    {
        DeviceProblem d(p);
        CUDA_CHECK(cudaMemset(d.y, 0, (size_t)T * M * sizeof(float)));
        for (int pass = 0; pass < 2; ++pass)
            for (int t = 0; t < T; ++t)
                launch_sym_int4_gemv_residual(d.packed, d.scales,
                                              (const float*)d.x + (size_t)t * K,
                                              (float*)d.y + (size_t)t * M, M, K, p.gs);
        const float rel = rel_frobenius(download(d.y, (size_t)T * M), twice);
        EXPECT_LE(rel, kGemvTol) << "GEMV residual rel_frobenius=" << rel;
    }
}
