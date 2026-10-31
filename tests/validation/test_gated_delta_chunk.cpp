// Chunked gated-delta-rule prefill kernel (launch_gated_delta_chunked_prefill):
// the primitive that carries the GatedDeltaNet recurrent state across a batched
// prefill tile for every AttnKind::Linear layer — 24 of Qwen3.5-9B's 32.
//
// Until now it had no CTest coverage: the only test was tests/standalone/
// test_gated_delta_chunk.cu, which CTest does not run AND which carries its own
// private copy of the kernel, so it could not catch a regression in the
// production one. These tests drive the production launcher.
//
// GROUND TRUTH is the sequential single-token recurrence the chunked algorithm
// replaces — the same math selective_scan_update_kernel runs per token —
// accumulated in FP64:
//     a_t    = exp(ld_t)                  (ld is the per-token LOG-decay, <= 0)
//     b_t    = beta_t
//     Sk[d]  = sum_i (a_t S[i,d]) k_t[i]
//     S[i,d] := a_t S[i,d] + b_t (v_t[d] - Sk[d]) k_t[i]
//     o_t[d] = sum_i S[i,d] q_t[i]        (readout uses the POST-write state)
// So this pins the chunked algebra (gate absorption, the UT transform, the
// intra-chunk cross terms and the state carry across chunk boundaries) against
// the recurrence it is derived from, not merely against itself.
#include <gtest/gtest.h>
#include <cmath>
#include <random>
#include <vector>

#include "common/cuda_test_utils.h"
#include "common.h"
#include "kernels/ssm_kernels.cuh"

namespace {

// Qwen3.5-9B linear-attention geometry (text_config): 32 value heads,
// key/value head dim 128. kDeltaChunk inside the kernel is 64.
constexpr int kH  = 32;
constexpr int kDk = 128;
constexpr int kDv = 128;
constexpr int kChunk = 64;

size_t idxKD(int t, int h, int i) { return ((size_t)t * kH + h) * kDk + i; }
size_t idxVD(int t, int h, int d) { return ((size_t)t * kH + h) * kDv + d; }
size_t idxS(int h, int i, int d)  { return ((size_t)h * kDk + i) * kDv + d; }

struct DeltaProblem {
    int L;
    std::vector<float> q, k, v, logdecay, beta, h0;
    std::vector<double> o_ref;   // [L, H, Dv]
    std::vector<double> s_ref;   // [H, Dk, Dv]
};

DeltaProblem make_problem(int L, unsigned seed) {
    DeltaProblem p;
    p.L = L;
    std::mt19937 rng(seed);
    std::normal_distribution<float> nrm(0.0f, 1.0f);
    std::uniform_real_distribution<float> u(0.05f, 0.95f);

    p.q.resize((size_t)L * kH * kDk);
    p.k.resize(p.q.size());
    p.v.resize((size_t)L * kH * kDv);
    p.logdecay.resize((size_t)L * kH);
    p.beta.resize((size_t)L * kH);
    p.h0.resize((size_t)kH * kDk * kDv);

    for (auto& x : p.q) x = nrm(rng) * 0.1f;
    for (auto& x : p.v) x = nrm(rng);
    for (auto& x : p.h0) x = nrm(rng) * 0.01f;
    // k arrives L2-normalized per head (launch_ssm_split_norm_broadcast does it),
    // which is what keeps the UT system well conditioned — generate it that way.
    for (int t = 0; t < L; ++t)
        for (int h = 0; h < kH; ++h) {
            double n2 = 0.0;
            for (int i = 0; i < kDk; ++i) {
                const float z = nrm(rng);
                p.k[idxKD(t, h, i)] = z;
                n2 += (double)z * z;
            }
            const float inv = (float)(1.0 / std::sqrt(n2 + 1e-12));
            for (int i = 0; i < kDk; ++i) p.k[idxKD(t, h, i)] *= inv;
        }
    // The log-decay must be <= 0 (it is dt * -exp(A_log)); beta is a sigmoid.
    for (auto& x : p.logdecay) x = -u(rng) * 0.3f;
    for (auto& x : p.beta) x = u(rng);

    p.o_ref.assign((size_t)L * kH * kDv, 0.0);
    p.s_ref.assign((size_t)kH * kDk * kDv, 0.0);
    for (int h = 0; h < kH; ++h) {
        std::vector<double> S((size_t)kDk * kDv);
        for (int i = 0; i < kDk; ++i)
            for (int d = 0; d < kDv; ++d) S[(size_t)i * kDv + d] = p.h0[idxS(h, i, d)];
        for (int t = 0; t < L; ++t) {
            const double a = std::exp((double)p.logdecay[(size_t)t * kH + h]);
            const double b = p.beta[(size_t)t * kH + h];
            std::vector<double> Sk(kDv, 0.0);
            for (int d = 0; d < kDv; ++d) {
                double acc = 0.0;
                for (int i = 0; i < kDk; ++i)
                    acc += a * S[(size_t)i * kDv + d] * (double)p.k[idxKD(t, h, i)];
                Sk[d] = acc;
            }
            for (int i = 0; i < kDk; ++i) {
                const double ki = p.k[idxKD(t, h, i)];
                for (int d = 0; d < kDv; ++d)
                    S[(size_t)i * kDv + d] = a * S[(size_t)i * kDv + d]
                                           + b * ((double)p.v[idxVD(t, h, d)] - Sk[d]) * ki;
            }
            for (int d = 0; d < kDv; ++d) {
                double acc = 0.0;
                for (int i = 0; i < kDk; ++i)
                    acc += S[(size_t)i * kDv + d] * (double)p.q[idxKD(t, h, i)];
                p.o_ref[idxVD(t, h, d)] = acc;
            }
        }
        for (int i = 0; i < kDk; ++i)
            for (int d = 0; d < kDv; ++d) p.s_ref[idxS(h, i, d)] = S[(size_t)i * kDv + d];
    }
    return p;
}

struct DeltaResult {
    std::vector<float> o, state;
};

// Runs the production kernel over the whole prompt in one launch, exactly as
// step_linear_attention_chunk does (h_prev aliases h_out: the kernel seeds from
// and writes back the same state slice).
DeltaResult run_kernel(const DeltaProblem& p) {
    CudaVector<float> dq(p.q.size()), dk(p.k.size()), dv(p.v.size());
    CudaVector<float> dld(p.logdecay.size()), dbeta(p.beta.size());
    CudaVector<float> dstate(p.h0.size());
    CudaVector<float> dout((size_t)p.L * kH * kDv);
    CudaVector<float> dscratch((size_t)kH * kChunk * kDv);
    dq.upload(p.q);
    dk.upload(p.k);
    dv.upload(p.v);
    dld.upload(p.logdecay);
    dbeta.upload(p.beta);
    dstate.upload(p.h0);

    blackwell::ssm::launch_gated_delta_chunked_prefill(
        dk, dq, dv, dld, dbeta, dstate, dout, dstate, dscratch,
        kH, p.L, kDk, kDv);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    DeltaResult r;
    r.o.resize((size_t)p.L * kH * kDv);
    r.state.resize(p.h0.size());
    dout.download(r.o);
    dstate.download(r.state);
    return r;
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

}  // namespace

class GatedDeltaChunkValidation : public test_utils::CudaTest {};

// FP32 accumulation over a chunk of 64 with L2-normalized keys: the measured
// error against FP64 is ~3.4e-07, so this bar is tight enough that a wrong
// cross term, a dropped decay or a mis-carried state lands far outside it
// (those land at 1e-2..1, not 1e-6).
constexpr float kDeltaTol = 1e-5f;

// C=1: the whole pipeline must collapse back to the single-token recurrence.
// This is the case the chunked derivation is checked against analytically, and
// the one a cross-term bug cannot hide in.
TEST_F(GatedDeltaChunkValidation, SingleTokenCollapsesToTheRecurrence) {
    const auto p = make_problem(/*L=*/1, 9001);
    const auto r = run_kernel(p);
    EXPECT_LE(rel_frobenius(r.o, p.o_ref), kDeltaTol) << "outputs";
    EXPECT_LE(rel_frobenius(r.state, p.s_ref), kDeltaTol) << "state carry";
}

// Shorter than one chunk: exercises the partial-chunk (cur < 64) path alone.
TEST_F(GatedDeltaChunkValidation, PartialChunk) {
    const auto p = make_problem(/*L=*/7, 9002);
    const auto r = run_kernel(p);
    EXPECT_LE(rel_frobenius(r.o, p.o_ref), kDeltaTol) << "outputs";
    EXPECT_LE(rel_frobenius(r.state, p.s_ref), kDeltaTol) << "state carry";
}

// Exactly one full chunk — no carry across a boundary.
TEST_F(GatedDeltaChunkValidation, ExactlyOneChunk) {
    const auto p = make_problem(/*L=*/kChunk, 9003);
    const auto r = run_kernel(p);
    EXPECT_LE(rel_frobenius(r.o, p.o_ref), kDeltaTol) << "outputs";
    EXPECT_LE(rel_frobenius(r.state, p.s_ref), kDeltaTol) << "state carry";
}

// Lengths that straddle chunk boundaries: the state carry from one chunk has to
// act as S_0 for the next, including a 1-token final chunk (L=65).
TEST_F(GatedDeltaChunkValidation, CarriesStateAcrossChunkBoundaries) {
    for (const int L : {kChunk + 1, 2 * kChunk, 2 * kChunk + 2, 4 * kChunk}) {
        const auto p = make_problem(L, 9100u + (unsigned)L);
        const auto r = run_kernel(p);
        EXPECT_LE(rel_frobenius(r.o, p.o_ref), kDeltaTol) << "outputs, L=" << L;
        EXPECT_LE(rel_frobenius(r.state, p.s_ref), kDeltaTol) << "state carry, L=" << L;
    }
}

// Decay near 1 (ld -> 0) keeps every intra-chunk cross term alive, so the
// exp(ld_t - ld_s) ladder and the full lower triangle are all load-bearing;
// a strong decay instead makes the chunk nearly diagonal. Run both so neither
// regime can hide a bug in the other.
TEST_F(GatedDeltaChunkValidation, HoldsAtBothDecayExtremes) {
    for (const float scale : {0.001f, 3.0f}) {
        auto p = make_problem(/*L=*/130, 9200u + (unsigned)(scale * 1000));
        std::mt19937 rng(4242);
        std::uniform_real_distribution<float> u(0.05f, 0.95f);
        for (auto& x : p.logdecay) x = -u(rng) * scale;
        // Recompute the reference for the new decays.
        const DeltaProblem q = [&] {
            DeltaProblem t = p;
            t.o_ref.assign(p.o_ref.size(), 0.0);
            t.s_ref.assign(p.s_ref.size(), 0.0);
            for (int h = 0; h < kH; ++h) {
                std::vector<double> S((size_t)kDk * kDv);
                for (int i = 0; i < kDk; ++i)
                    for (int d = 0; d < kDv; ++d) S[(size_t)i * kDv + d] = t.h0[idxS(h, i, d)];
                for (int tt = 0; tt < t.L; ++tt) {
                    const double a = std::exp((double)t.logdecay[(size_t)tt * kH + h]);
                    const double b = t.beta[(size_t)tt * kH + h];
                    std::vector<double> Sk(kDv, 0.0);
                    for (int d = 0; d < kDv; ++d) {
                        double acc = 0.0;
                        for (int i = 0; i < kDk; ++i)
                            acc += a * S[(size_t)i * kDv + d] * (double)t.k[idxKD(tt, h, i)];
                        Sk[d] = acc;
                    }
                    for (int i = 0; i < kDk; ++i) {
                        const double ki = t.k[idxKD(tt, h, i)];
                        for (int d = 0; d < kDv; ++d)
                            S[(size_t)i * kDv + d] = a * S[(size_t)i * kDv + d]
                                + b * ((double)t.v[idxVD(tt, h, d)] - Sk[d]) * ki;
                    }
                    for (int d = 0; d < kDv; ++d) {
                        double acc = 0.0;
                        for (int i = 0; i < kDk; ++i)
                            acc += S[(size_t)i * kDv + d] * (double)t.q[idxKD(tt, h, i)];
                        t.o_ref[idxVD(tt, h, d)] = acc;
                    }
                }
                for (int i = 0; i < kDk; ++i)
                    for (int d = 0; d < kDv; ++d) t.s_ref[idxS(h, i, d)] = S[(size_t)i * kDv + d];
            }
            return t;
        }();
        const auto r = run_kernel(q);
        EXPECT_LE(rel_frobenius(r.o, q.o_ref), kDeltaTol) << "outputs, decay scale " << scale;
        EXPECT_LE(rel_frobenius(r.state, q.s_ref), kDeltaTol) << "state, decay scale " << scale;
    }
}
