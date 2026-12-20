// The gated full-attention chunk stages (Qwen3.5's 8 non-linear layers,
// head_dim 256): de-interleave query|gate, partial half-split RoPE, KV append
// into the dedicated FP32 cache, and the online-softmax attention over it.
//
// Three of these four had NO CTest coverage of their own before: qg_split and
// full_attention_decode had none anywhere, and kv_append / rope_partial were only
// exercised incidentally (test_kv_evict drives them to build a cache it then
// evicts from; test_rope_interleaved uses rope_partial as the half-split
// *contrast* to GLM-4's pairing). Nothing checked them against a reference, and
// nothing checked the token-batched launches that replaced the per-token sweep in
// step_full_attention_chunk (P6, docs/PERF_QWEN35_HYBRID.md).
//
// Two bars, same reasoning as test_ssm_chunk_assembly.cpp:
//  * vs the per-token sweep, EXACT (`*MatchesSingleTokenLoop`). A token axis on
//    grid.y must not reassociate anything; byte equality is the only honest bar.
//    For the attention this also pins the claim the batching rests on: once the
//    whole chunk's K/V is appended, token t attending over 0..pos+t IS the causal
//    mask, so it does not depend on token t-1's attention having run.
//  * vs an FP64 reference, to tolerance, because the sweep itself was unchecked.
#include <gtest/gtest.h>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include <algorithm>
#include <vector>

#include "common/cuda_test_utils.h"
#include "common.h"
#include "kernels/full_attention.cuh"

namespace {

// Qwen3.5-9B gated full-attention geometry (text_config): 16 query heads, 4 KV
// heads (GQA 4), head_dim 256, rotary_dim 64 of those 256 (partial rotary).
constexpr int kHq = 16;
constexpr int kHkv = 4;
constexpr int kDh = 256;
constexpr int kRot = 64;
constexpr int kMsl = 512;
constexpr float kTheta = 10000.0f;

std::vector<float> random_floats(size_t n, unsigned seed, float scale) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nrm(0.0f, 1.0f);
    std::vector<float> v(n);
    for (auto& e : v) e = nrm(rng) * scale;
    return v;
}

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

}  // namespace

class FullAttentionChunkValidation : public test_utils::CudaTest {};

#ifdef BLACKWELL_Q4_DRAFTS
#include "kernels/q4_indexer.cuh"
#ifdef BLACKWELL_QSA_RESEARCH
#include <bit>
#include "../../research/qsa_prefill/connected.h"
#endif
namespace {
using namespace blackwell::qwen4;
using Q4CudaIndexer = test_utils::CudaStreamTest;

TEST_F(Q4CudaIndexer, CausalTop512TiesAndSplitPoolReplay) {
    // Two unpooled rows before the chunk. Group 512 only becomes visible
    // on the final token. All earlier groups tie after the ReLU.
    constexpr int start = 2046, count = 6, capacity = 2052, groups = capacity/4;
    std::vector<float> projection(count*640);
    for (int t = 0; t < count; ++t) {
        for (int h = 0; h < 4; ++h) projection[t*640 + h*128 + 64] = 1;
        projection[t*640 + 512 + 64] = t < 2 ? -1.f : 1.f;
    }
    CudaVector<float> x(count*640), q(count*512), keys(groups*128), tail(3*128), scores(count*groups);
    CudaVector<__nv_bfloat16> qnorm(128), knorm(128);
    CudaVector<int> ids(count*2051);
    x.upload(projection);
    ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
    auto chunk = [&](size_t i, size_t t) {
        return Indexer{start+int(i),int(t),capacity, {x.d_ptr+i*640,t*640}, {qnorm,128}, {knorm,128},
                       {q.d_ptr+i*512,t*512}, {keys,groups*128}, {tail,3*128},
                       {scores.d_ptr+i*groups,t*groups}, {ids.d_ptr+i*2051,t*2051}};
    };
    auto invalid = chunk(0,count);
    invalid.start++;
    EXPECT_EQ(launch_indexer(invalid,stream), cudaErrorInvalidValue);
    invalid = chunk(0,count);
    invalid.tail.data = keys.d_ptr;
    EXPECT_EQ(launch_indexer(invalid,stream), cudaErrorInvalidValue);
    std::vector<int> selected, replay;
    std::vector<float> actual, cache, sequential;
    ASSERT_EQ(launch_indexer(chunk(0,count),stream), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    ids.download(selected);
    scores.download(actual);
    keys.download(cache);
    for (int t = 0; t < count; ++t) {
        const int end = start+t+1;
        for (int j = 0; j < 2048; ++j) {
            const int expected = end == capacity ? (j < 4 ? j+2048 : j-4)
                                                 : (j < 4*(end/4) ? j : -1);
            ASSERT_EQ(selected[t*2051+j], expected) << t << " " << j;
        }
        for (int j = 0; j < 3; ++j)
            EXPECT_EQ(selected[t*2051+2048+j], j < end%4 ? end-end%4+j : -1);
        if (end < capacity)
            EXPECT_EQ(actual[t*groups+512], -std::numeric_limits<float>::infinity());
    }
    EXPECT_NEAR(actual.back(), 4*std::sqrt(128.) / (1 + 128e-6), 2e-5);
    ASSERT_EQ(cudaMemsetAsync(tail.d_ptr,0,3*128*sizeof(float),stream), cudaSuccess);
    ASSERT_EQ(cudaMemsetAsync(ids.d_ptr,0,selected.size()*sizeof(int),stream), cudaSuccess);
    for (int t = 0; t < count; ++t)
        ASSERT_EQ(launch_indexer(chunk(t,1),stream), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    ids.download(replay);
    EXPECT_EQ(replay, selected);
    keys.download(sequential);
    expect_bitwise_equal(sequential, cache, "pooled keys");
    scores.download(sequential);
    expect_bitwise_equal(sequential, actual, "group scores");

#ifdef BLACKWELL_QSA_RESEARCH
    // Exercise the long stable merge with padding, then put the only
    // positive group in its third run. The same six projection rows isolate
    // channel 64 outside RoPE, so all earlier scores are exactly zero.
    constexpr int long_capacity = 4100, long_groups = long_capacity/4;
    CudaVector<float> history(long_groups*128), extended(count*long_groups);
    auto op = chunk(0,count);
    op.capacity = long_capacity;
    op.keys = {history,long_groups*128};
    op.scores = {extended,count*long_groups};
    EXPECT_EQ(launch_indexer(op,stream,true),cudaErrorInvalidValue);
    for (int stop : {capacity,long_capacity}) {
        op.start = stop-count;
        std::vector<float> scalar;
        for (bool tiled : {false,true}) {
            SCOPED_TRACE(stop);
            SCOPED_TRACE(tiled);
            ASSERT_EQ(cudaMemset(history.d_ptr,0,history.num_elements*sizeof(float)),cudaSuccess);
            ASSERT_EQ(cudaMemset(tail.d_ptr,0,tail.num_elements*sizeof(float)),cudaSuccess);
            ASSERT_EQ(cudaMemset(ids.d_ptr,0x7f,ids.num_elements*sizeof(int)),cudaSuccess);
            ASSERT_EQ(cudaMemset(extended.d_ptr,0xff,extended.num_elements*sizeof(float)),cudaSuccess);
            ASSERT_EQ(connected_indexer(op,tiled),cudaSuccess);
            ASSERT_EQ(cudaStreamSynchronize(nullptr),cudaSuccess);
            ids.download(replay);
            extended.download(actual);
            for (int t = 0; t < count; ++t) {
                const int end = op.start+t+1;
                for (int g = 0; g < long_groups; ++g) {
                    const float score = actual[t*long_groups+g];
                    // At stop 2052 the stable merge reads two 512-group
                    // runs. The tiled producer must leave the extra slot
                    // outside both runs untouched. The full scalar launch
                    // and the 4100-token case still write every slot.
                    if (tiled && stop == capacity && g == 1024) {
                        ASSERT_EQ(std::bit_cast<uint32_t>(score),0xffffffffu);
                    } else if (g >= end/4) {
                        ASSERT_EQ(score,-std::numeric_limits<float>::infinity());
                    } else if (end == stop && g == stop/4-1) {
                        ASSERT_TRUE(std::isfinite(score) && score > 0);
                    } else {
                        ASSERT_EQ(score,0.f);
                    }
                }
                for (int j = 0; j < 2048; ++j) {
                    const int expected = end == stop ? (j < 4 ? stop-4+j : j-4)
                                                     : (j < 4*(end/4) ? j : -1);
                    ASSERT_EQ(replay[t*2051+j],expected) << t << " " << j;
                }
                for (int j = 0; j < 3; ++j)
                    ASSERT_EQ(replay[t*2051+2048+j],j < end%4 ? end-end%4+j : -1);
            }
            if (tiled) {
                const int written = stop == capacity ? 1024 : long_groups;
                for (int t = 0; t < count; ++t)
                    ASSERT_EQ(0,std::memcmp(actual.data()+t*long_groups,
                                           scalar.data()+t*long_groups,written*sizeof(float)));
            } else scalar = actual;
        }
    }
#endif
}

TEST_F(Q4CudaIndexer, SelectedAttentionDeduplicatesAndExcludesFutureKv) {
    std::vector<int> selected(2*2051, -1);
    selected[0] = 0;
    selected[1] = 1;
    selected[2051] = selected[2052] = 1;
    selected.back() = 0;
    std::vector<float> values(4*512, std::numeric_limits<float>::quiet_NaN());
    for (int i = 0; i < 1024; ++i) values[i] = float(i/256);
    CudaVector<float> q(8192), k(2048), v(2048), out(8192);
    CudaVector<int> ids(selected.size());
    ids.upload(selected);
    v.upload(values);
    SelectedAttention op{0,2,4, {q,8192}, {k,2048}, {v,2048}, {ids,4102}, {out,8192}};
    ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
    ASSERT_EQ(launch_selected_attention(op, stream), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    std::vector<float> got;
    out.download(got);
    for (int i = 0; i < 8192; ++i)
        ASSERT_EQ(got[i], i/4096 + (i%4096)/2048);
    op.output.data = q.d_ptr;
    EXPECT_EQ(launch_selected_attention(op, stream), cudaErrorInvalidValue);
}
} // namespace
#endif

// ============================================================================
// launch_qg_split_batched
// ============================================================================

// q_proj emits [query(head_dim) | gate(head_dim)] per head (HF torch.chunk);
// getting the halves the wrong way round is a silent quality bug, so check the
// split against the layout directly as well as against the sweep.
TEST_F(FullAttentionChunkValidation, QgSplitBatchedMatchesSingleTokenLoop) {
    for (int N : {1, 5, 64}) {
        const size_t qg_row = (size_t)kHq * kDh * 2;
        const size_t q_row = (size_t)kHq * kDh;
        const auto qg = random_floats((size_t)N * qg_row, 6100u + (unsigned)N, 1.0f);

        CudaVector<float> dqg(qg.size());
        dqg.upload(qg);

        std::vector<float> sq((size_t)N * q_row), sg(sq.size());
        {
            CudaVector<float> q(q_row), g(q_row);
            std::vector<float> hq(q_row), hg(q_row);
            for (int t = 0; t < N; ++t) {
                launch_qg_split(dqg.d_ptr + (size_t)t * qg_row, q, g, kHq, kDh);
                CUDA_CHECK(cudaGetLastError());
                q.download(hq); g.download(hg);
                std::memcpy(&sq[(size_t)t * q_row], hq.data(), q_row * sizeof(float));
                std::memcpy(&sg[(size_t)t * q_row], hg.data(), q_row * sizeof(float));
            }
        }

        std::vector<float> bq, bg;
        {
            CudaVector<float> q((size_t)N * q_row), g((size_t)N * q_row);
            launch_qg_split_batched(dqg, q, g, kHq, kDh, N);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
            q.download(bq); g.download(bg);
        }
        expect_bitwise_equal(bq, sq, "qg_split query half");
        expect_bitwise_equal(bg, sg, "qg_split gate half");

        // And the layout itself: query is the FIRST head_dim of each head's pair.
        for (int t = 0; t < N; ++t)
            for (int h = 0; h < kHq; ++h)
                for (int d = 0; d < kDh; d += 37) {
                    const size_t src = (size_t)t * qg_row + (size_t)h * 2 * kDh + d;
                    const size_t dst = (size_t)t * q_row + (size_t)h * kDh + d;
                    ASSERT_EQ(bq[dst], qg[src]) << "query half at t=" << t << " h=" << h;
                    ASSERT_EQ(bg[dst], qg[src + kDh]) << "gate half at t=" << t << " h=" << h;
                }
    }
}

// ============================================================================
// launch_rope_partial_inplace_batched
// ============================================================================

// Row t must be rotated for start_pos + t, and channels [rotary_dim, head_dim)
// must come through strictly untouched (Qwen3.5 rotates 64 of 256).
TEST_F(FullAttentionChunkValidation, RopePartialBatchedMatchesSingleTokenLoop) {
    for (int start_pos : {0, 1, 377}) {
        const int N = 64;
        const size_t row = (size_t)kHq * kDh;
        const auto x = random_floats((size_t)N * row, 6200u + (unsigned)start_pos, 1.0f);

        std::vector<float> sweep;
        {
            CudaVector<float> d(x.size());
            d.upload(x);
            for (int t = 0; t < N; ++t) {
                launch_rope_partial_inplace(d.d_ptr + (size_t)t * row, start_pos + t,
                                            kHq, kDh, kRot, kTheta);
                CUDA_CHECK(cudaGetLastError());
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            d.download(sweep);
        }
        std::vector<float> batched;
        {
            CudaVector<float> d(x.size());
            d.upload(x);
            launch_rope_partial_inplace_batched(d, start_pos, N, kHq, kDh, kRot, kTheta);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
            d.download(batched);
        }
        expect_bitwise_equal(batched, sweep, "batched partial RoPE");

        // The pass-through tail: anything beyond rotary_dim is bit-preserved.
        for (int t = 0; t < N; ++t)
            for (int h = 0; h < kHq; ++h)
                for (int d = kRot; d < kDh; d += 29) {
                    const size_t i = (size_t)t * row + (size_t)h * kDh + d;
                    ASSERT_EQ(batched[i], x[i]) << "channel " << d << " must be untouched";
                }
    }
}

// Rotating the K chunk uses a different head count than the Q chunk, so the
// per-token stride must come from num_heads and not from the Q geometry.
TEST_F(FullAttentionChunkValidation, RopePartialBatchedKvHeadCountMatchesLoop) {
    const int N = 33, start_pos = 11;
    const size_t row = (size_t)kHkv * kDh;
    const auto x = random_floats((size_t)N * row, 6301, 1.0f);

    std::vector<float> sweep, batched;
    {
        CudaVector<float> d(x.size());
        d.upload(x);
        for (int t = 0; t < N; ++t) {
            launch_rope_partial_inplace(d.d_ptr + (size_t)t * row, start_pos + t,
                                        kHkv, kDh, kRot, kTheta);
            CUDA_CHECK(cudaGetLastError());
        }
        d.download(sweep);
    }
    {
        CudaVector<float> d(x.size());
        d.upload(x);
        launch_rope_partial_inplace_batched(d, start_pos, N, kHkv, kDh, kRot, kTheta);
        CUDA_CHECK(cudaGetLastError());
        d.download(batched);
    }
    expect_bitwise_equal(batched, sweep, "batched partial RoPE, KV head count");
}

// ============================================================================
// launch_kv_append_batched
// ============================================================================

// Slot start_pos + t per row, every (head, token) distinct. Appending at a
// non-zero start_pos is the chunk-after-the-first case, and the slots BEFORE
// start_pos must survive untouched — that is the carried prompt history.
TEST_F(FullAttentionChunkValidation, KvAppendBatchedMatchesSingleTokenLoop) {
    for (int start_pos : {0, 64, 130}) {
        const int N = 64;
        const size_t row = (size_t)kHkv * kDh;
        const size_t cache = (size_t)kHkv * kMsl * kDh;
        const auto k = random_floats((size_t)N * row, 6400u + (unsigned)start_pos, 1.0f);
        const auto v = random_floats((size_t)N * row, 6500u + (unsigned)start_pos, 1.0f);
        const auto k0 = random_floats(cache, 6600, 1.0f);   // pre-existing history
        const auto v0 = random_floats(cache, 6700, 1.0f);

        CudaVector<float> dk(k.size()), dv(v.size());
        dk.upload(k); dv.upload(v);

        std::vector<float> sk, sv, bk, bv;
        {
            CudaVector<float> kc(cache), vc(cache);
            kc.upload(k0); vc.upload(v0);
            for (int t = 0; t < N; ++t) {
                launch_kv_append(dk.d_ptr + (size_t)t * row, dv.d_ptr + (size_t)t * row,
                                 kc, vc, start_pos + t, kHkv, kDh, kMsl);
                CUDA_CHECK(cudaGetLastError());
            }
            kc.download(sk); vc.download(sv);
        }
        {
            CudaVector<float> kc(cache), vc(cache);
            kc.upload(k0); vc.upload(v0);
            launch_kv_append_batched(dk, dv, kc, vc, start_pos, kHkv, kDh, kMsl, N);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
            kc.download(bk); vc.download(bv);
        }
        expect_bitwise_equal(bk, sk, "batched K append");
        expect_bitwise_equal(bv, sv, "batched V append");

        // Slots outside [start_pos, start_pos+N) are untouched history.
        for (int h = 0; h < kHkv; ++h)
            for (int p = 0; p < kMsl; p += 7) {
                if (p >= start_pos && p < start_pos + N) continue;
                const size_t i = ((size_t)h * kMsl + p) * kDh + 3;
                ASSERT_EQ(bk[i], k0[i]) << "K history clobbered at head " << h << " pos " << p;
                ASSERT_EQ(bv[i], v0[i]) << "V history clobbered at head " << h << " pos " << p;
            }
    }
}

// ============================================================================
// launch_full_attention_decode_batched
// ============================================================================

namespace {

struct AttnProblem {
    int N = 0;
    int start_pos = 0;
    std::vector<float> q;        // [N, Hq, Dh]
    std::vector<float> kc, vc;   // [Hkv, msl, Dh]
};

AttnProblem make_attn_problem(int N, int start_pos, unsigned seed) {
    AttnProblem p;
    p.N = N;
    p.start_pos = start_pos;
    p.q = random_floats((size_t)N * kHq * kDh, seed, 0.5f);
    // Only slots 0..start_pos+N-1 are ever read; fill the whole cache anyway so a
    // kernel that over-reads its window produces garbage instead of zeros.
    p.kc = random_floats((size_t)kHkv * kMsl * kDh, seed ^ 0x1234u, 0.5f);
    p.vc = random_floats((size_t)kHkv * kMsl * kDh, seed ^ 0x5678u, 0.5f);
    return p;
}

// The sweep this replaced, verbatim: one launch per token at its own position.
std::vector<float> attn_sweep(const AttnProblem& p) {
    const size_t row = (size_t)kHq * kDh;
    CudaVector<float> dq(p.q.size()), dkc(p.kc.size()), dvc(p.vc.size());
    CudaVector<float> dout((size_t)p.N * row);
    dq.upload(p.q); dkc.upload(p.kc); dvc.upload(p.vc);
    for (int t = 0; t < p.N; ++t) {
        launch_full_attention_decode(dq.d_ptr + (size_t)t * row, dkc, dvc,
                                     dout.d_ptr + (size_t)t * row,
                                     p.start_pos + t, kHq, kHkv, kDh, kMsl);
        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> out;
    dout.download(out);
    return out;
}

std::vector<float> attn_batched(const AttnProblem& p) {
    const size_t row = (size_t)kHq * kDh;
    CudaVector<float> dq(p.q.size()), dkc(p.kc.size()), dvc(p.vc.size());
    CudaVector<float> dout((size_t)p.N * row);
    dq.upload(p.q); dkc.upload(p.kc); dvc.upload(p.vc);
    test_utils::poison(dout);
    launch_full_attention_decode_batched(dq, dkc, dvc, dout, p.start_pos,
                                         kHq, kHkv, kDh, kMsl, p.N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> out;
    dout.download(out);
    return out;
}

// FP64 softmax attention, GQA-aware, scale = head_dim^-0.5, over 0..start_pos+t.
// The kernel truncates its result to bf16 (parity with the PyTorch bf16
// reference), so the comparison bar below is bf16's, not FP32's.
std::vector<double> attn_reference(const AttnProblem& p) {
    const double scale = 1.0 / std::sqrt((double)kDh);
    const int gqa = kHq / kHkv;
    std::vector<double> out((size_t)p.N * kHq * kDh, 0.0);
    for (int t = 0; t < p.N; ++t) {
        const int pos = p.start_pos + t;
        for (int qh = 0; qh < kHq; ++qh) {
            const int kvh = qh / gqa;
            std::vector<double> score(pos + 1);
            double m = -std::numeric_limits<double>::infinity();
            for (int s = 0; s <= pos; ++s) {
                double dot = 0.0;
                for (int d = 0; d < kDh; ++d)
                    dot += (double)p.q[((size_t)t * kHq + qh) * kDh + d]
                         * (double)p.kc[((size_t)kvh * kMsl + s) * kDh + d];
                score[s] = dot * scale;
                m = std::max(m, score[s]);
            }
            double l = 0.0;
            for (int s = 0; s <= pos; ++s) { score[s] = std::exp(score[s] - m); l += score[s]; }
            for (int d = 0; d < kDh; ++d) {
                double acc = 0.0;
                for (int s = 0; s <= pos; ++s)
                    acc += score[s] * (double)p.vc[((size_t)kvh * kMsl + s) * kDh + d];
                out[((size_t)t * kHq + qh) * kDh + d] = acc / l;
            }
        }
    }
    return out;
}

}  // namespace

// The whole batching argument in one test: with the chunk's K/V already in the
// cache, a (head, token) grid gives byte-for-byte what the per-token sweep gave.
// Three start positions, because the per-block context length is start_pos + t.
TEST_F(FullAttentionChunkValidation, AttentionBatchedMatchesSingleTokenLoop) {
    for (int start_pos : {0, 64, 130}) {
        const auto p = make_attn_problem(/*N=*/64, start_pos, 6800u + (unsigned)start_pos);
        expect_bitwise_equal(attn_batched(p), attn_sweep(p), "batched gated attention");
    }
}

// Ragged chunk lengths, including the single-token chunk the decode launcher
// itself takes (N=1 must reduce to exactly that call).
TEST_F(FullAttentionChunkValidation, AttentionBatchedRaggedChunkMatchesLoop) {
    for (int N : {1, 3, 65}) {
        const auto p = make_attn_problem(N, /*start_pos=*/7, 6900u + (unsigned)N);
        expect_bitwise_equal(attn_batched(p), attn_sweep(p), "ragged batched attention");
    }
}

// Against FP64, so the online-softmax rescale, the GQA head mapping and the
// 1/sqrt(head_dim) scale are pinned and not merely self-consistent. The kernel
// emits bf16-truncated results, whose relative precision is ~2^-8, so the bar is
// 1e-2 relative with an absolute floor — tight enough that a wrong head mapping
// or a missing rescale (both land at O(1)) cannot pass.
TEST_F(FullAttentionChunkValidation, AttentionBatchedMatchesFp64Reference) {
    const auto p = make_attn_problem(/*N=*/9, /*start_pos=*/23, 7001);
    const auto got = attn_batched(p);
    const auto ref64 = attn_reference(p);
    std::vector<float> ref(ref64.size());
    for (size_t i = 0; i < ref64.size(); ++i) ref[i] = (float)ref64[i];
    EXPECT_LE(test_utils::max_rel_error(got, ref, /*denom_floor=*/1e-2f), 1e-2f);
}

// A query head must read ONLY its GQA group's KV head. Zeroing the V plane of
// group 0 and leaving the others random forces the first gqa query heads to
// output exactly zero and the rest not to — a mapping bug flips both.
TEST_F(FullAttentionChunkValidation, AttentionBatchedRespectsTheGqaMapping) {
    auto p = make_attn_problem(/*N=*/4, /*start_pos=*/5, 7101);
    const int gqa = kHq / kHkv;
    std::fill(p.vc.begin(), p.vc.begin() + (size_t)kMsl * kDh, 0.0f);   // kv head 0
    const auto got = attn_batched(p);
    for (int t = 0; t < p.N; ++t) {
        double z = 0.0, nz = 0.0;
        for (int qh = 0; qh < kHq; ++qh)
            for (int d = 0; d < kDh; ++d) {
                const double a = std::abs(got[((size_t)t * kHq + qh) * kDh + d]);
                if (qh < gqa) z += a; else nz += a;
            }
        EXPECT_EQ(z, 0.0) << "query heads in group 0 must see only the zeroed V head, t=" << t;
        EXPECT_GT(nz, 0.0) << "other groups must be unaffected, t=" << t;
    }
}

// ============================================================================
// launch_gate_sigmoid_mul over a whole chunk
// ============================================================================

// Elementwise, so the chunk path just passes N*q_dim. Pin that, since the gate
// is what makes these layers "gated attention" and a stride bug would silently
// gate every token with token 0's gate.
TEST_F(FullAttentionChunkValidation, GateSigmoidMulIsWidthAgnostic) {
    const int N = 64;
    const size_t row = (size_t)kHq * kDh;
    const auto o = random_floats((size_t)N * row, 7201, 1.0f);
    const auto g = random_floats((size_t)N * row, 7202, 2.0f);

    CudaVector<float> dg(g.size());
    dg.upload(g);

    std::vector<float> wide, sweep;
    {
        CudaVector<float> d(o.size());
        d.upload(o);
        launch_gate_sigmoid_mul(d, dg, (int)((size_t)N * row));
        CUDA_CHECK(cudaGetLastError());
        d.download(wide);
    }
    {
        CudaVector<float> d(o.size());
        d.upload(o);
        for (int t = 0; t < N; ++t) {
            launch_gate_sigmoid_mul(d.d_ptr + (size_t)t * row, dg.d_ptr + (size_t)t * row,
                                    (int)row);
            CUDA_CHECK(cudaGetLastError());
        }
        d.download(sweep);
    }
    expect_bitwise_equal(wide, sweep, "chunk-wide output gating");
}
