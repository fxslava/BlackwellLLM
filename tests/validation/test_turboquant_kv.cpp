// TurboQuant compressed KV store, write side and read side, at Qwen3.5's gated
// full-attention geometry (16 query heads, 4 KV heads, head_dim 256) -- the
// layers this work exists to compress. Four things are established here:
//
//   1. the store the kernel writes IS the format: code words bit-exact against
//      an independently-packed reference, scales exact, and the exact window
//      holding what the window rule says it holds;
//   2. a batched (prefill) append writes the same store as a token-at-a-time
//      (decode) append, including the ring-aliasing rule;
//   3. decode attention over codes matches the fp64 reference operator, and the
//      context split (S > 1) is mathematically the single-block path;
//   4. the quality the compression actually costs, measured against exact fp32
//      attention over the same history -- including the case that justifies the
//      exact sink/recent window's existence.
//
// No checkpoint and no golden dumps: this is the `validation` label, so it runs
// on synthetic rows and must stay fast.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

#include "common/cuda_test_utils.h"
#include "common/turboquant_reference.h"
#include "kernels/attention.cuh"            // attn::kSplitKMaxSplits
#include "kernels/turboquant_attention.cuh"
#include "kernels/turboquant_cache.cuh"
#include "kernels/turboquant_codec.cuh"
#include "kernels/turboquant_project.cuh"

namespace {

namespace tq = blackwell::tq;
using test_utils::TqRefGeometry;

class TurboQuantKv : public test_utils::CudaTest {};

constexpr int kMaxSeq = 512;

// Qwen3.5 hybrid full-attention layer: Hq 16, Hkv 4, Dh 256, with the shipping
// 4-bit K / 2-bit V plan and the default exact window.
TqRefGeometry qwen35_geometry() { return TqRefGeometry{}; }

// The device-side store plus the scratch the two launchers need. Every buffer is
// sized once from the geometry, as the engine's manager does -- nothing here
// allocates per step.
class Store {
public:
    Store(const TqRefGeometry& g, int max_seq_len)
        : g_(g), msl_(max_seq_len),
          d_k_codes(tq::code_plane_words(g.kv_heads, max_seq_len, g.head_dim, g.k_mode)),
          d_v_codes(tq::code_plane_words(g.kv_heads, max_seq_len, g.head_dim, g.v_mode)),
          d_k_scale(tq::scale_plane_floats(g.kv_heads, max_seq_len)),
          d_v_scale(tq::scale_plane_floats(g.kv_heads, max_seq_len)),
          d_exact_k(std::max<size_t>(
              1, tq::exact_plane_floats(g.kv_heads, g.head_dim, g.sink, g.recent))),
          d_exact_v(std::max<size_t>(
              1, tq::exact_plane_floats(g.kv_heads, g.head_dim, g.sink, g.recent))),
          d_signs(tq::sign_mask_words(g.head_dim)),
          d_Q(static_cast<size_t>(g.q_heads) * g.head_dim),
          d_Qp(static_cast<size_t>(g.q_heads) * g.head_dim),
          d_O(static_cast<size_t>(g.q_heads) * g.head_dim),
          d_scratch(tq::decode_scratch_floats(g.q_heads, g.head_dim,
                                              blackwell::attn::kSplitKMaxSplits)) {
        signs_.resize(tq::sign_mask_words(g.head_dim));
        tq::fill_sign_bits(signs_.data(), g.head_dim);
        d_signs.upload(signs_);
    }

    const std::vector<uint32_t>& signs() const { return signs_; }
    bool windowed() const { return (g_.sink + g_.recent) > 0; }
    float* exact_k() { return windowed() ? static_cast<float*>(d_exact_k) : nullptr; }
    float* exact_v() { return windowed() ? static_cast<float*>(d_exact_v) : nullptr; }

    // K/V are [num_tokens][kv_heads][head_dim] in the ORIGINAL basis.
    void append(const std::vector<float>& K, const std::vector<float>& V,
                int start_pos, int num_tokens) {
        CudaVector<float> dK(K.size()), dV(V.size());
        dK.upload(K);
        dV.upload(V);
        launch_tq_kv_append(dK, dV, d_k_codes, d_v_codes, d_k_scale, d_v_scale,
                            exact_k(), exact_v(), start_pos, num_tokens,
                            g_.kv_heads, g_.head_dim, msl_, g_.sink, g_.recent,
                            tq::codec_of(g_.k_mode), tq::codec_of(g_.v_mode), d_signs);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    std::vector<float> decode(const std::vector<float>& Q, int pos, int splits) {
        d_Q.upload(Q);
        launch_tq_project(d_Q, d_Qp, 1, g_.q_heads, g_.head_dim, d_signs);
        launch_tq_full_attention_decode(
            d_Qp, d_k_codes, d_v_codes, d_k_scale, d_v_scale, exact_k(), exact_v(),
            d_O, d_scratch, splits, pos, g_.q_heads, g_.kv_heads, g_.head_dim, msl_,
            g_.sink, g_.recent, tq::codec_of(g_.k_mode), tq::codec_of(g_.v_mode),
            d_signs);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> out(static_cast<size_t>(g_.q_heads) * g_.head_dim);
        d_O.download(out);
        return out;
    }

    std::vector<uint32_t> k_codes() { return download(d_k_codes); }
    std::vector<uint32_t> v_codes() { return download(d_v_codes); }
    std::vector<float> k_scales() { return download(d_k_scale); }
    std::vector<float> v_scales() { return download(d_v_scale); }
    std::vector<float> exact_k_plane() { return download(d_exact_k); }
    std::vector<float> exact_v_plane() { return download(d_exact_v); }

private:
    template <typename T>
    static std::vector<T> download(CudaVector<T>& v) {
        std::vector<T> h(v.num_elements);
        v.download(h);
        return h;
    }

    TqRefGeometry g_;
    int msl_;
    CudaVector<uint32_t> d_k_codes, d_v_codes;
    CudaVector<float> d_k_scale, d_v_scale, d_exact_k, d_exact_v;
    CudaVector<uint32_t> d_signs;
    CudaVector<float> d_Q, d_Qp, d_O, d_scratch;
    std::vector<uint32_t> signs_;
};

// A synthetic history in the original basis, [n][kv_heads][head_dim].
struct History {
    std::vector<float> k, v;
};

History make_history(const TqRefGeometry& g, int n, unsigned seed) {
    const size_t elems = static_cast<size_t>(n) * g.kv_heads * g.head_dim;
    return History{test_utils::random_normal(elems, seed, 0.6f),
                   test_utils::random_normal(elems, seed + 1u, 0.9f)};
}

// --------------------------------------------------------------------------
// 1. the store is the format
// --------------------------------------------------------------------------

TEST_F(TurboQuantKv, AppendWritesTheReferenceStore) {
    const TqRefGeometry g = qwen35_geometry();
    constexpr int kTokens = 5;
    Store store(g, kMaxSeq);
    const History h = make_history(g, kTokens, 31337u);
    store.append(h.k, h.v, /*start_pos=*/0, kTokens);

    const auto p = test_utils::tq_projection_dense(g.head_dim, store.signs());
    const auto k_words = store.k_codes();
    const auto v_words = store.v_codes();
    const auto k_scale = store.k_scales();
    const auto v_scale = store.v_scales();
    const size_t wpr_k = tq::code_words_per_row(g.head_dim, g.k_mode);
    const size_t wpr_v = tq::code_words_per_row(g.head_dim, g.v_mode);

    int compared = 0, exempt = 0;
    for (int t = 0; t < kTokens; ++t)
        for (int hh = 0; hh < g.kv_heads; ++hh) {
            const size_t row = static_cast<size_t>(t) * g.kv_heads + hh;
            SCOPED_TRACE("token " + std::to_string(t) + " head " + std::to_string(hh));

            for (int plane = 0; plane < 2; ++plane) {
                const tq::CodecMode mode = plane ? g.v_mode : g.k_mode;
                const float* src = plane ? h.v.data() : h.k.data();
                std::vector<double> x(g.head_dim);
                for (int i = 0; i < g.head_dim; ++i)
                    x[i] = src[row * g.head_dim + i];

                const auto y = test_utils::tq_project_dense(x.data(), p, g.head_dim);
                const auto enc = test_utils::tq_encode_ref(y, mode);

                // The scale is stored verbatim in fp32, so the only gap is the
                // kernel's fp32 shuffle-tree sum against the reference's fp64 one.
                const float got_scale = (plane ? v_scale : k_scale)
                    [static_cast<size_t>(hh) * kMaxSeq + t];
                EXPECT_NEAR(got_scale, enc.scale, 2e-6f * enc.scale) << "plane " << plane;

                // Unpacking with an independent reader pins the bit layout
                // (LSB-first in logical order) as well as the codes themselves.
                const size_t wpr = plane ? wpr_v : wpr_k;
                const uint32_t* words = (plane ? v_words : k_words).data()
                                        + (static_cast<size_t>(hh) * kMaxSeq + t) * wpr;
                const auto got = test_utils::tq_unpack_ref(words, g.head_dim, mode);
                const auto margins = test_utils::tq_boundary_margins(y, enc.scale, mode);

                for (int i = 0; i < g.head_dim; ++i) {
                    // Two encoders that round differently -- threshold walk on
                    // the device, nearest-centroid search in fp64 here -- can
                    // only disagree on a coordinate sitting inside the fp32
                    // noise floor of a decision threshold. Those are exempt and
                    // counted; everything else must be bit-exact.
                    if (margins[static_cast<size_t>(i)] < 1e-5) { ++exempt; continue; }
                    ASSERT_EQ(got[static_cast<size_t>(i)], enc.codes[static_cast<size_t>(i)])
                        << "plane " << plane << " coord " << i;
                    ++compared;
                }
            }
        }
    const int total = kTokens * g.kv_heads * 2 * g.head_dim;
    EXPECT_EQ(compared + exempt, total);
    // Boundary-straddling coordinates are rare; if this ever grows, the two
    // encoders have drifted rather than merely rounded differently.
    EXPECT_LT(exempt, total / 500) << exempt << " of " << total << " exempt";
}

TEST_F(TurboQuantKv, ExactWindowHoldsTheProjectedRow) {
    const TqRefGeometry g = qwen35_geometry();
    constexpr int kTokens = 3;
    Store store(g, kMaxSeq);
    const History h = make_history(g, kTokens, 5150u);
    store.append(h.k, h.v, 0, kTokens);

    const auto p = test_utils::tq_projection_dense(g.head_dim, store.signs());
    const auto plane = store.exact_k_plane();
    const int window = g.sink + g.recent;

    for (int t = 0; t < kTokens; ++t)
        for (int hh = 0; hh < g.kv_heads; ++hh) {
            // pos == kTokens - 1, so every token is inside the window.
            const int slot = tq::window_slot(t, kTokens - 1, g.sink, g.recent);
            ASSERT_GE(slot, 0);
            std::vector<double> x(g.head_dim);
            for (int i = 0; i < g.head_dim; ++i)
                x[i] = h.k[(static_cast<size_t>(t) * g.kv_heads + hh) * g.head_dim + i];
            const auto y = test_utils::tq_project_dense(x.data(), p, g.head_dim);

            for (int i = 0; i < g.head_dim; ++i)
                ASSERT_NEAR(plane[(static_cast<size_t>(hh) * window + slot) * g.head_dim + i],
                            static_cast<float>(y[i]), 2e-5f)
                    << "token " << t << " head " << hh << " coord " << i;
        }
}

// --------------------------------------------------------------------------
// 2. prefill and decode write the same store
// --------------------------------------------------------------------------

TEST_F(TurboQuantKv, BatchedAppendMatchesTokenAtATime) {
    const TqRefGeometry g = qwen35_geometry();
    const int n = 300;                      // wider than `recent`, so the ring aliases
    const History h = make_history(g, n, 2718u);

    Store batched(g, kMaxSeq);
    batched.append(h.k, h.v, 0, n);

    Store one_at_a_time(g, kMaxSeq);
    const size_t row = static_cast<size_t>(g.kv_heads) * g.head_dim;
    for (int t = 0; t < n; ++t) {
        const std::vector<float> k(h.k.begin() + static_cast<ptrdiff_t>(t * row),
                                   h.k.begin() + static_cast<ptrdiff_t>((t + 1) * row));
        const std::vector<float> v(h.v.begin() + static_cast<ptrdiff_t>(t * row),
                                   h.v.begin() + static_cast<ptrdiff_t>((t + 1) * row));
        one_at_a_time.append(k, v, t, 1);
    }

    EXPECT_EQ(batched.k_codes(), one_at_a_time.k_codes());
    EXPECT_EQ(batched.v_codes(), one_at_a_time.v_codes());
    EXPECT_EQ(batched.k_scales(), one_at_a_time.k_scales());
    EXPECT_EQ(batched.v_scales(), one_at_a_time.v_scales());

    // The exact window must agree for every token still inside it; slots whose
    // token has already left carry stale rows in the sequential case (it wrote
    // the ring every step) and are never read, so they are excluded.
    const auto a = batched.exact_k_plane();
    const auto b = one_at_a_time.exact_k_plane();
    const int window = g.sink + g.recent;
    for (int t = 0; t < n; ++t) {
        const int slot = tq::window_slot(t, n - 1, g.sink, g.recent);
        if (slot < 0) continue;
        for (int hh = 0; hh < g.kv_heads; ++hh)
            for (int i = 0; i < g.head_dim; ++i) {
                const size_t j = (static_cast<size_t>(hh) * window + slot) * g.head_dim + i;
                ASSERT_EQ(a[j], b[j]) << "token " << t << " slot " << slot;
            }
    }
}

// --------------------------------------------------------------------------
// 3. the read side is the reference operator
// --------------------------------------------------------------------------

TEST_F(TurboQuantKv, DecodeMatchesTheFp64ReferenceOperator) {
    const TqRefGeometry g = qwen35_geometry();
    const int n = 300;                      // 168 compressed + 132 exact
    const int pos = n - 1;
    const History h = make_history(g, n, 8128u);
    const auto q = test_utils::random_normal(
        static_cast<size_t>(g.q_heads) * g.head_dim, 4u, 0.7f);

    Store store(g, kMaxSeq);
    store.append(h.k, h.v, 0, n);
    const auto gpu = store.decode(q, pos, /*splits=*/1);
    const auto ref = test_utils::tq_reference_decode(g, q, h.k, h.v, pos, store.signs());

    // Both sides truncate the result to bf16 (as the uncompressed Qwen3.5 path
    // does), so single channels may differ by a bf16 ULP; the operator itself is
    // pinned by the cosine.
    EXPECT_GT(test_utils::tq_cosine(gpu, ref), 0.99999);
    EXPECT_LT(test_utils::max_rel_error(gpu, ref, 1e-2f), 1e-2f);
}

TEST_F(TurboQuantKv, ContextSplitIsTheSameOperator) {
    const TqRefGeometry g = qwen35_geometry();
    const int n = 400;
    const int pos = n - 1;
    const History h = make_history(g, n, 1618u);
    const auto q = test_utils::random_normal(
        static_cast<size_t>(g.q_heads) * g.head_dim, 7u, 0.7f);

    Store store(g, kMaxSeq);
    store.append(h.k, h.v, 0, n);

    const auto single = store.decode(q, pos, /*splits=*/1);
    for (int splits : {2, 8, 16}) {
        SCOPED_TRACE(splits);
        const auto split = store.decode(q, pos, splits);
        // Same arithmetic in a different summation order, then the same bf16
        // truncation: equality to within one ULP of the output grid.
        EXPECT_GT(test_utils::tq_cosine(single, split), 0.9999999);
        EXPECT_LT(test_utils::max_rel_error(split, single, 1e-2f), 8e-3f);
    }
}

// A sequence shorter than sink + recent is entirely inside the exact window, so
// NOTHING is quantized and the operator must reproduce exact attention up to the
// rotation's own round-trip noise. This is the cleanest separation of the two
// error sources in the whole suite: if this test shows quantization-sized error,
// the window is not being read.
TEST_F(TurboQuantKv, ShortSequenceIsLossless) {
    const TqRefGeometry g = qwen35_geometry();
    const int n = g.sink + g.recent - 8;    // every token in the window
    const int pos = n - 1;
    const History h = make_history(g, n, 999u);
    const auto q = test_utils::random_normal(
        static_cast<size_t>(g.q_heads) * g.head_dim, 13u, 0.7f);

    Store store(g, kMaxSeq);
    store.append(h.k, h.v, 0, n);
    const auto gpu = store.decode(q, pos, /*splits=*/1);
    const auto exact = test_utils::tq_exact_decode(g, q, h.k, h.v, pos);

    EXPECT_GT(test_utils::tq_cosine(gpu, exact), 0.9999999);
}

// The engine keeps ONE allocation per plane for all 8 of Qwen3.5's
// full-attention layers and offsets into it by the layer's ordinal
// (BlackwellEngine::Impl::tq_full_attention_step). That striding is the likeliest
// wiring bug -- a wrong stride reads a neighbouring layer's codes, which still
// decodes to plausible-looking numbers. This reproduces the engine's layout and
// pins it: two layers, different histories, each must decode to its own answer
// and be untouched by the other's writes.
TEST_F(TurboQuantKv, PerLayerPlanesDoNotAlias) {
    const TqRefGeometry g = qwen35_geometry();
    constexpr int kLayers = 3;
    const int n = 200;
    const int pos = n - 1;

    // Per-layer strides, exactly as the engine computes them.
    const size_t k_stride = tq::code_plane_words(g.kv_heads, kMaxSeq, g.head_dim, g.k_mode);
    const size_t v_stride = tq::code_plane_words(g.kv_heads, kMaxSeq, g.head_dim, g.v_mode);
    const size_t s_stride = tq::scale_plane_floats(g.kv_heads, kMaxSeq);
    const size_t e_stride = tq::exact_plane_floats(g.kv_heads, g.head_dim, g.sink, g.recent);

    CudaVector<uint32_t> d_k_codes(kLayers * k_stride), d_v_codes(kLayers * v_stride);
    CudaVector<float> d_k_scale(kLayers * s_stride), d_v_scale(kLayers * s_stride);
    CudaVector<float> d_exact_k(kLayers * e_stride), d_exact_v(kLayers * e_stride);
    CudaVector<uint32_t> d_signs(tq::sign_mask_words(g.head_dim));
    std::vector<uint32_t> signs(tq::sign_mask_words(g.head_dim));
    tq::fill_sign_bits(signs.data(), g.head_dim);
    d_signs.upload(signs);

    CudaVector<float> d_Q(static_cast<size_t>(g.q_heads) * g.head_dim);
    CudaVector<float> d_Qp(static_cast<size_t>(g.q_heads) * g.head_dim);
    CudaVector<float> d_O(static_cast<size_t>(g.q_heads) * g.head_dim);
    CudaVector<float> d_scratch(tq::decode_scratch_floats(
        g.q_heads, g.head_dim, blackwell::attn::kSplitKMaxSplits));

    // A distinct history per layer, written in INTERLEAVED layer order so a
    // stride bug cannot be masked by one layer simply being written last.
    std::vector<History> hist;
    for (int l = 0; l < kLayers; ++l) hist.push_back(make_history(g, n, 600u + 17u * l));

    const size_t row = static_cast<size_t>(g.kv_heads) * g.head_dim;
    for (int t = 0; t < n; ++t)
        for (int l = 0; l < kLayers; ++l) {
            const History& h = hist[static_cast<size_t>(l)];
            CudaVector<float> dK(row), dV(row);
            const std::vector<float> k(h.k.begin() + static_cast<ptrdiff_t>(t * row),
                                       h.k.begin() + static_cast<ptrdiff_t>((t + 1) * row));
            const std::vector<float> v(h.v.begin() + static_cast<ptrdiff_t>(t * row),
                                       h.v.begin() + static_cast<ptrdiff_t>((t + 1) * row));
            dK.upload(k);
            dV.upload(v);
            launch_tq_kv_append(dK, dV,
                                static_cast<uint32_t*>(d_k_codes) + l * k_stride,
                                static_cast<uint32_t*>(d_v_codes) + l * v_stride,
                                static_cast<float*>(d_k_scale) + l * s_stride,
                                static_cast<float*>(d_v_scale) + l * s_stride,
                                static_cast<float*>(d_exact_k) + l * e_stride,
                                static_cast<float*>(d_exact_v) + l * e_stride,
                                t, 1, g.kv_heads, g.head_dim, kMaxSeq, g.sink, g.recent,
                                tq::codec_of(g.k_mode), tq::codec_of(g.v_mode), d_signs);
            CUDA_CHECK(cudaGetLastError());
        }
    CUDA_CHECK(cudaDeviceSynchronize());

    const auto q = test_utils::random_normal(
        static_cast<size_t>(g.q_heads) * g.head_dim, 55u, 0.7f);
    d_Q.upload(q);
    launch_tq_project(d_Q, d_Qp, 1, g.q_heads, g.head_dim, d_signs);

    for (int l = 0; l < kLayers; ++l) {
        SCOPED_TRACE("layer " + std::to_string(l));
        launch_tq_full_attention_decode(
            d_Qp,
            static_cast<const uint32_t*>(d_k_codes) + l * k_stride,
            static_cast<const uint32_t*>(d_v_codes) + l * v_stride,
            static_cast<const float*>(d_k_scale) + l * s_stride,
            static_cast<const float*>(d_v_scale) + l * s_stride,
            static_cast<const float*>(d_exact_k) + l * e_stride,
            static_cast<const float*>(d_exact_v) + l * e_stride,
            d_O, d_scratch, /*splits=*/4, pos, g.q_heads, g.kv_heads, g.head_dim, kMaxSeq,
            g.sink, g.recent, tq::codec_of(g.k_mode), tq::codec_of(g.v_mode), d_signs);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> got(static_cast<size_t>(g.q_heads) * g.head_dim);
        d_O.download(got);

        const History& h = hist[static_cast<size_t>(l)];
        const auto want = test_utils::tq_reference_decode(g, q, h.k, h.v, pos, signs);
        EXPECT_GT(test_utils::tq_cosine(got, want), 0.99999);

        // And it must NOT match a different layer's history -- otherwise the
        // check above would pass even with every layer reading plane 0.
        for (int other = 0; other < kLayers; ++other) {
            if (other == l) continue;
            const History& ho = hist[static_cast<size_t>(other)];
            const auto wrong = test_utils::tq_reference_decode(g, q, ho.k, ho.v, pos, signs);
            EXPECT_LT(test_utils::tq_cosine(got, wrong), 0.99)
                << "layer " << l << " decoded layer " << other << "'s history";
        }
    }
}

// --------------------------------------------------------------------------
// 4. what the compression costs
// --------------------------------------------------------------------------

TEST_F(TurboQuantKv, CompressionRatioAtQwen35Geometry) {
    const TqRefGeometry g = qwen35_geometry();
    // The fp32 store this replaces: K and V, one float per coordinate per head.
    const double fp32 = 2.0 * g.kv_heads * g.head_dim * sizeof(float);
    const double tq_bytes = tq::bytes_per_token(g.kv_heads, g.head_dim, g.k_mode, g.v_mode);

    EXPECT_DOUBLE_EQ(fp32, 8192.0);         // bytes per token per full-attn layer
    EXPECT_DOUBLE_EQ(tq_bytes, 800.0);      // 128 B K codes + 64 B V codes + 8 B scales
    EXPECT_GT(fp32 / tq_bytes, 10.0);

    // The exact window is a fixed cost per layer, not per token: 4 KV heads x
    // 132 slots x 256 coords x 4 B x 2 planes.
    EXPECT_EQ(tq::exact_plane_floats(g.kv_heads, g.head_dim, g.sink, g.recent) * sizeof(float),
              540672u);
}

// What the compression costs. Three measured points, because the answer depends
// entirely on WHERE the softmax puts its weight, and the V plane's width is the
// knob that decides it:
//
//   near-uniform attention  -- the many compressed values are averaged, so their
//     independent errors cancel down by ~1/sqrt(n_eff). The exact context vector
//     is itself a near-total cancellation of n random rows, though, so the
//     residue it is measured against is small: this is the metric's worst case,
//     not the operator's.
//   peaked attention on a COMPRESSED token -- no averaging left. The output is
//     one decoded value row, so the cosine IS the codec's own fidelity: ~0.95 at
//     2 bits (9.3 dB), ~0.995 at 4 bits (20.2 dB). This is the case that decides
//     whether a retrieval-heavy workload can afford 2-bit values, and it is why
//     the V width is a config knob and not a constant.
//   peaked attention on a WINDOWED token -- exact, see the next test.
//
// The floors sit just below the observed values; these are the numbers
// docs/TURBOQUANT_KV.md quotes.
TEST_F(TurboQuantKv, QualityAgainstExactAttention) {
    const int n = 384;                      // 252 compressed + 132 exact
    const int pos = n - 1;

    struct Case {
        tq::CodecMode v_mode;
        float q_sigma;      // sets how peaked the softmax is
        double floor;
        const char* label;
    };
    const Case cases[] = {
        {tq::CodecMode::Lloyd2, 0.7f, 0.94,  "V2, near-uniform attention"},
        {tq::CodecMode::Lloyd2, 4.0f, 0.93,  "V2, attention peaked on a compressed token"},
        {tq::CodecMode::Lloyd4, 4.0f, 0.98,  "V4, attention peaked on a compressed token"},
    };

    for (const Case& cs : cases) {
        TqRefGeometry g = qwen35_geometry();
        g.v_mode = cs.v_mode;
        const History h = make_history(g, n, 24601u);
        Store store(g, kMaxSeq);
        store.append(h.k, h.v, 0, n);

        const auto q = test_utils::random_normal(
            static_cast<size_t>(g.q_heads) * g.head_dim, 17u, cs.q_sigma);
        const auto gpu = store.decode(q, pos, /*splits=*/8);
        const auto exact = test_utils::tq_exact_decode(g, q, h.k, h.v, pos);
        const double cos = test_utils::tq_cosine(gpu, exact);
        std::cout << "[turboquant] cosine vs exact fp32 attention -- " << cs.label
                  << ": " << cos << "\n";
        EXPECT_GT(cos, cs.floor) << cs.label;
    }
}

// The exact window is not a nicety. When attention concentrates on recent
// tokens -- the regime that matters for a streaming translator -- reading those
// rows verbatim instead of from 2-bit codes is the difference between a context
// vector that tracks exact attention and one that does not. This is the checked
// form of the finding that makes the validator refuse recent == 0.
TEST_F(TurboQuantKv, ExactWindowCarriesRecentlyFocusedAttention) {
    TqRefGeometry windowed = qwen35_geometry();
    TqRefGeometry bare = qwen35_geometry();
    bare.sink = 0;
    bare.recent = 0;

    const int n = 320;
    const int pos = n - 1;
    const History h = make_history(windowed, n, 7777u);

    // Point every query head at the newest key, so the softmax collapses onto
    // the tail of the window.
    std::vector<float> q(static_cast<size_t>(windowed.q_heads) * windowed.head_dim);
    const int gqa = windowed.q_heads / windowed.kv_heads;
    for (int qh = 0; qh < windowed.q_heads; ++qh) {
        const int kvh = qh / gqa;
        const size_t src = (static_cast<size_t>(pos) * windowed.kv_heads + kvh)
                           * windowed.head_dim;
        for (int i = 0; i < windowed.head_dim; ++i)
            q[static_cast<size_t>(qh) * windowed.head_dim + i] = h.k[src + i] * 6.0f;
    }

    Store with_window(windowed, kMaxSeq);
    with_window.append(h.k, h.v, 0, n);
    Store without(bare, kMaxSeq);
    without.append(h.k, h.v, 0, n);

    const auto exact = test_utils::tq_exact_decode(windowed, q, h.k, h.v, pos);
    const double cos_window = test_utils::tq_cosine(with_window.decode(q, pos, 1), exact);
    const double cos_bare = test_utils::tq_cosine(without.decode(q, pos, 1), exact);

    std::cout << "[turboquant] focused attention cosine: window " << cos_window
              << " vs no window " << cos_bare << "\n";
    EXPECT_GT(cos_window, cos_bare);
    EXPECT_GT(cos_window, 0.9999);
}

}  // namespace
