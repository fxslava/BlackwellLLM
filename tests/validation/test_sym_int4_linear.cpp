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
#include <algorithm>
#include <cstring>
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

// with_ref = false skips the O(T*M*K) FP64 reference, for the tests that only
// compare two kernel results against each other. The format requires K to be a
// multiple of 8 (one int32 is 8 inputs) and gs to divide K (one scale per whole
// group) -- outside that there is no reference to build and no kernel contract
// to test.
SymInt4Problem make_problem(int M, int K, int gs, int T, unsigned seed,
                            bool with_ref = true) {
    SymInt4Problem p{M, K, gs, T, {}, {}, {}, {}};
    const int words = K / 8, groups = K / gs;
    EXPECT_EQ(0, K % 8) << "weight_packed is [M, K/8]: K must be a whole number of words";
    EXPECT_EQ(0, K % gs) << "weight_scale is [M, K/gs]: gs must divide K";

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

    if (!with_ref) return p;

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

// The batched GEMM over a split-K workspace. `force_splits` of 0 asks for the
// launcher's own rule; > 0 forces exactly that many splits (the only way a
// test can exercise a split count this device's rule would not pick).
std::vector<float> run_batched_splitk(const SymInt4Problem& p, int force_splits,
                                      size_t capacity_floats) {
    DeviceProblem d(p);
    CudaVector<float> ws(capacity_floats > 0 ? capacity_floats : 1);
    SymInt4SplitKWorkspace splitk{ws, capacity_floats, force_splits};
    launch_batched_sym_int4_gemm(d.packed, d.scales, d.x, d.y,
                                 p.M, p.K, p.gs, p.T, splitk);
    return download(d.y, (size_t)p.T * p.M);
}

// The launcher's grid cap, recovered from the public workspace bound (which is
// kMaxGridBlocksPerSm * sm_count * kBM * kBN floats). Lets a test predict
// whether the rule has room to split a given shape on THIS device instead of
// hardcoding an SM count.
int launcher_grid_cap() {
    return (int)(sym_int4_gemm_splitk_workspace_floats() / (64u * 64u));
}

// Relative Frobenius error between two fp32 results (the split-K path against
// the single-split one, where neither is the FP64 reference).
float rel_frobenius_f32(const std::vector<float>& a, const std::vector<float>& b) {
    std::vector<double> bd(b.begin(), b.end());
    return rel_frobenius(a, bd);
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

// ---------------------------------------------------------------------------
// Split-K (docs/PERF_QWEN35_HYBRID.md, P7 item 1). At the prefill tile the grid
// is out_features/64 blocks, so the narrow projections leave two thirds of the
// GPU idle; the launcher slices the K loop to grow the grid. This path is NOT
// bitwise against the single-split one -- slicing the K reduction reassociates
// an fp32 sum -- so it is judged against the FP64 reference and against the
// single-split result, and separately required to be deterministic.
// ---------------------------------------------------------------------------

// Agreement between the split-K and single-split paths. Both are TF32 Tensor-
// Core results of the same exact dequantized weights, differing only in the
// order the K terms are summed, so the gap is pure reassociation: measured
// 1.3e-05 (3 splits of K=4096) to 5.2e-05 (12 splits of K=12288). The bar is
// ~20x that, which still leaves no room for a misplaced slice -- a wrong
// k_lo/k_hi lands the error near 1.0, not near a tolerance.
constexpr float kSplitKAgreementTol = 1e-3f;

TEST_F(SymInt4Validation, SplitKMatchesReferenceOnRealShapes) {
    struct { int M, K; const char* what; } shapes[] = {
        {12288, 4096,  "mlp.gate/up_proj"},
        { 8192, 4096,  "fa.q_proj / la.in_proj_qkv"},
        { 4096, 4096,  "la.out_proj / fa.o_proj"},
        { 4096, 12288, "mlp.down_proj"},
    };
    const size_t cap = sym_int4_gemm_splitk_workspace_floats();
    ASSERT_GT(cap, 0u) << "no device workspace bound";

    for (const auto& s : shapes) {
        const auto p = make_problem(s.M, s.K, /*gs=*/32, /*T=*/64, 909u + (unsigned)s.M);
        const std::vector<float> single = run_batched(p);
        // 1 is the production rule's own answer for the widest shape; 2 and 3
        // are what it picks for the narrow ones. All three are forced here so
        // the coverage does not depend on the SM count of the test machine.
        for (const int splits : {1, 2, 3}) {
            const std::vector<float> got = run_batched_splitk(p, splits, cap);
            const float vs_ref = rel_frobenius(got, p.ref);
            const float vs_one = rel_frobenius_f32(got, single);
            EXPECT_LE(vs_ref, kBatchedTol) << s.what << " splits=" << splits
                                           << " vs FP64 rel_frobenius=" << vs_ref;
            EXPECT_LE(vs_one, kSplitKAgreementTol)
                << s.what << " splits=" << splits
                << " vs single-split rel_frobenius=" << vs_one;
        }
    }
}

// K slices are whole kBK (32) staging steps, so a split count that does not
// divide K leaves the LAST slice short -- and K itself need not be a multiple
// of 32 either. Both edges at once, including group sizes larger than a slice
// (gs=128 against a 96-wide slice), which puts a scale-group boundary INSIDE a
// slice: the kernel indexes scales by absolute k, and this is what pins that.
TEST_F(SymInt4Validation, SplitKRaggedReductionSplit) {
    struct { int M, K, gs, T, splits; } cases[] = {
        {256,  320,  32,  64, 4},   // 320 = 3x96 + 32   (uneven last slice)
        {256,  384, 128,  64, 4},   // gs 128 > the 96-wide slice: a scale-group
                                    // boundary lands INSIDE slices 2 and 3
        {512, 1024,  32,  64, 5},   // 1024 = 4x224 + 128
        {128,  104,   4,  17, 2},   // K not a multiple of kBK, ragged T too
        {70,   320,  32,   9, 2},   // M and T off every tile boundary
    };
    const size_t cap = sym_int4_gemm_splitk_workspace_floats();
    for (const auto& c : cases) {
        const auto p = make_problem(c.M, c.K, c.gs, c.T, 1010u + (unsigned)c.K);
        const std::vector<float> got = run_batched_splitk(p, c.splits, cap);
        const float rel = rel_frobenius(got, p.ref);
        EXPECT_LE(rel, kBatchedTol) << "M=" << c.M << " K=" << c.K << " gs=" << c.gs
                                    << " T=" << c.T << " splits=" << c.splits
                                    << " rel_frobenius=" << rel;
    }
}

// The contract that keeps every existing call site honest: one split IS the
// pre-split-K kernel, byte for byte. Compared with memcmp, not a tolerance --
// a tolerance is exactly what would hide an accidental reassociation here.
// Three ways of asking for one split must all land on the same bytes: no
// workspace at all, a workspace with zero capacity, and force_splits = 1.
TEST_F(SymInt4Validation, SplitKSingleSplitIsBitwiseIdentical) {
    const auto p = make_problem(/*M=*/1024, /*K=*/4096, /*gs=*/32, /*T=*/64, 1111);
    const std::vector<float> none = run_batched(p);
    const std::vector<float> zero_cap = run_batched_splitk(p, /*force=*/0, /*cap=*/0);
    const std::vector<float> forced_one =
        run_batched_splitk(p, /*force=*/1, sym_int4_gemm_splitk_workspace_floats());

    ASSERT_EQ(none.size(), zero_cap.size());
    EXPECT_EQ(0, std::memcmp(none.data(), zero_cap.data(), none.size() * sizeof(float)))
        << "a zero-capacity workspace must not change the result";
    EXPECT_EQ(0, std::memcmp(none.data(), forced_one.data(), none.size() * sizeof(float)))
        << "force_splits=1 must not change the result";
}

// The reason the cross-split reduction is a second kernel over a partials
// buffer and NOT an atomicAdd epilogue: the result has to be reproducible.
// Repeated launches of the same split-K problem must agree byte for byte, which
// an atomic accumulation -- ordered by block scheduling -- would not.
TEST_F(SymInt4Validation, SplitKIsRunToRunDeterministic) {
    const auto p = make_problem(/*M=*/4096, /*K=*/12288, /*gs=*/32, /*T=*/64, 1212);
    const size_t cap = sym_int4_gemm_splitk_workspace_floats();
    const std::vector<float> a = run_batched_splitk(p, /*force=*/3, cap);
    for (int rep = 0; rep < 3; ++rep) {
        const std::vector<float> b = run_batched_splitk(p, /*force=*/3, cap);
        ASSERT_EQ(a.size(), b.size());
        EXPECT_EQ(0, std::memcmp(a.data(), b.data(), a.size() * sizeof(float)))
            << "split-K is not run-to-run deterministic (repeat " << rep << ")";
    }
}

// The rule's two jobs, predicted from what the rule actually depends on -- the
// grid cap, recovered from the public workspace bound -- rather than from a
// hardcoded SM count, so this does not become a test of the machine it runs on.
// Three regimes, and the middle one is deliberately weak:
//   room for >= 3 slices  -> it MUST split (the shapes split-K exists for);
//   room for < 2          -> it MUST stay bitwise (a hard limit, not a policy);
//   in between            -> correctness only. There the cost model can tie --
//                            12288x4096 at T=64 is grid 192 of a 384 cap, where
//                            2 splits of half the K cost exactly what 1 split
//                            of all of it does -- and the tie-break keeps the
//                            bitwise path. Measured: splitting it is 0.8%
//                            SLOWER, inside this machine's drift.
// No FP64 reference here: these shapes are about WHETHER the rule split, and
// SplitKMatchesReferenceOnRealShapes already pins the accuracy of both paths.
TEST_F(SymInt4Validation, SplitKRuleSplitsOnlyUnderfilledGrids) {
    struct { int M, K, T; } shapes[] = {
        { 4096,  4096,  64},   // grid 64   -- the shape split-K exists for
        { 4096, 12288,  64},   // grid 64
        { 8192,  4096,  64},   // grid 128
        {12288,  4096,  64},   // grid 192  -- the tie, on a 48-SM part
        {12288,  4096, 512},   // grid 1536 -- past the cap on any device
    };
    const size_t cap = sym_int4_gemm_splitk_workspace_floats();
    const int grid_cap = launcher_grid_cap();
    ASSERT_GT(grid_cap, 0);

    for (const auto& s : shapes) {
        const auto p = make_problem(s.M, s.K, /*gs=*/32, s.T, 1313u + (unsigned)s.M,
                                    /*with_ref=*/false);
        const std::vector<float> single = run_batched(p);
        const std::vector<float> ruled = run_batched_splitk(p, /*force=*/0, cap);
        const size_t bytes = single.size() * sizeof(float);

        const int base = ((s.M + 63) / 64) * ((s.T + 63) / 64);
        const int room = std::min<int>({grid_cap / base,
                                        (int)(cap / ((size_t)s.T * s.M)),
                                        s.K / 512});
        if (room >= 3) {
            EXPECT_NE(0, std::memcmp(single.data(), ruled.data(), bytes))
                << s.M << "x" << s.K << " T=" << s.T << ": grid " << base
                << " leaves room for " << room
                << " slices of a " << grid_cap
                << "-block cap, yet the rule did not split";
        } else if (room < 2) {
            EXPECT_EQ(0, std::memcmp(single.data(), ruled.data(), bytes))
                << s.M << "x" << s.K << " T=" << s.T << ": grid " << base
                << " has no room to split in a " << grid_cap
                << "-block cap, so the result must stay bitwise";
        }
        EXPECT_LE(rel_frobenius_f32(ruled, single), kSplitKAgreementTol)
            << s.M << "x" << s.K << " T=" << s.T;
    }
}

// The residual contract under split-K: the reduction kernel adds the summed
// planes into the accumulator ONCE per launch. Two launches on a zeroed buffer
// must land on 2x the reference -- not 2x*splits (a per-split +=) and not 1x
// (a lost accumulate). This is the o_proj / down_proj path, and down_proj is
// the shape split-K was written for.
TEST_F(SymInt4Validation, SplitKResidualAccumulatesExactlyOnce) {
    const int M = 512, K = 1024, T = 64;
    const auto p = make_problem(M, K, /*gs=*/32, T, 1414);
    std::vector<double> twice(p.ref.size());
    for (size_t i = 0; i < p.ref.size(); ++i) twice[i] = 2.0 * p.ref[i];

    const size_t cap = sym_int4_gemm_splitk_workspace_floats();
    DeviceProblem d(p);
    CudaVector<float> ws(cap);
    SymInt4SplitKWorkspace splitk{ws, cap, /*force_splits=*/4};
    CUDA_CHECK(cudaMemset(d.y, 0, (size_t)T * M * sizeof(float)));
    launch_batched_sym_int4_gemm_residual(d.packed, d.scales, d.x, d.y,
                                          M, K, p.gs, T, splitk);
    launch_batched_sym_int4_gemm_residual(d.packed, d.scales, d.x, d.y,
                                          M, K, p.gs, T, splitk);
    const float rel = rel_frobenius(download(d.y, (size_t)T * M), twice);
    EXPECT_LE(rel, kBatchedTol) << "split-K residual rel_frobenius=" << rel;
}

// A workspace smaller than the split the rule (or the caller) would like must
// cost throughput, never correctness: the launcher clamps the split count to
// what fits instead of writing past the buffer. Capacity for exactly two planes
// against a forced request for eight.
TEST_F(SymInt4Validation, SplitKClampsToWorkspaceCapacity) {
    const int M = 512, K = 2048, T = 64;
    const auto p = make_problem(M, K, /*gs=*/32, T, 1515);
    const std::vector<float> single = run_batched(p);
    for (const size_t planes : {(size_t)0, (size_t)1, (size_t)2, (size_t)3}) {
        const std::vector<float> got =
            run_batched_splitk(p, /*force=*/8, planes * (size_t)T * M);
        EXPECT_LE(rel_frobenius(got, p.ref), kBatchedTol) << "planes=" << planes;
        EXPECT_LE(rel_frobenius_f32(got, single), kSplitKAgreementTol)
            << "planes=" << planes;
    }
}
