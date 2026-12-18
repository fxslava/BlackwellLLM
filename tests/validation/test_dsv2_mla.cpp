#include "common/cuda_test_utils.h"
#include "common/moe_fixture.h"
#include "dsv2_mla.h"
#include "kernels/dsv2_mla.cuh"
#include "memory_pool.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <vector>

namespace {

using blackwell::dsv2::Mla;
using blackwell::dsv2::mla_attention;
using Dsv2Mla = test_utils::CudaTest;
constexpr double kScale = 0.11472138679292612;

ModelConfig lite() {
    ModelConfig c{};
    c.num_layers = 1;
    c.weight_prefix = "model.";
    c.hidden_dim = 2048;
    c.num_attention_heads = c.num_key_value_heads = 16;
    c.head_dim = 192;
    c.rotary_dim = 64;
    c.max_position_embeddings = 163840;
    c.rms_norm_eps = 1e-6f;
    c.rope_theta = 10000;
    c.mla = {512,128,128,40,32,1,0.707f,0.707f,4096};
    return c;
}

TEST(Dsv2MlaCpu, GeometryBudgetAndCompressedLayerStride) {
    auto c = lite();
    const auto one = Mla::bytes(c, 128);
    c.num_layers = 27;
    EXPECT_EQ(Mla::bytes(c, 128) - one, 26u * 128 * (512 + 64) * sizeof(float));
    EXPECT_THROW(Mla::bytes(c, 0), std::invalid_argument);
    EXPECT_THROW(Mla::bytes(c, 129), std::invalid_argument);
    for (auto* dim : {&c.hidden_dim, &c.head_dim, &c.num_key_value_heads, &c.num_attention_heads,
                      &c.rotary_dim, &c.mla.kv_rank, &c.mla.non_rotary_dim, &c.mla.value_dim}) {
        ++*dim;
        EXPECT_THROW(Mla::bytes(c, 32), std::invalid_argument);
        --*dim;
    }
}

TEST_F(Dsv2Mla, ExpandedFp64OracleAndCausalMask) {
    // All channels active. Cross warp boundaries and exercise the last slot.
    constexpr size_t rows = 33, pos = 95, count = rows + pos;
    auto q = test_utils::random_uniform(rows * 3072, 231);
    auto kv = test_utils::random_uniform(count * 4096, 232);
    auto r = test_utils::random_uniform(count * 64, 233);
    CudaVector<float> dq(q.size()), dk(kv.size()), dr(r.size()), out(rows * 2048);
    dq.upload(q);
    dk.upload(kv);
    dr.upload(r);
    const auto run = [&] {
        return mla_attention(dq, dk, dr, out, pos, rows, static_cast<float>(kScale));
    };
    ASSERT_EQ(run(), cudaSuccess);
    std::vector<float> result;
    out.download(result);
    for (size_t t = 0; t < rows; ++t) {
        for (size_t h = 0; h < 16; ++h) {
            const auto* query = &q[(t * 16 + h) * 192];
            std::vector<double> p(pos + t + 1);
            for (size_t s = 0; s < p.size(); ++s) {
                for (size_t j = 0; j < 192; ++j) {
                    const double key = j < 128 ? kv[(s * 16 + h) * 256 + j] : r[s * 64 + j - 128];
                    p[s] += query[j] * key;
                }
                p[s] *= kScale;
            }
            const double peak = *std::max_element(p.begin(), p.end());
            double sum = 0;
            for (auto& v : p) sum += (v = std::exp(v - peak));
            for (size_t j = 0; j < 128; ++j) {
                double ref = 0;
                for (size_t s = 0; s < p.size(); ++s)
                    ref += p[s] * kv[(s * 16 + h) * 256 + 128 + j] / sum;
                ASSERT_NEAR(result[(t * 16 + h) * 128 + j], ref, 2e-5 + 2e-5 * std::abs(ref));
            }
        }
    }

    std::fill(kv.end() - 4096, kv.end(), std::numeric_limits<float>::quiet_NaN());
    dk.upload(kv);
    ASSERT_EQ(run(), cudaSuccess);
    std::vector<float> poisoned;
    out.download(poisoned);
    EXPECT_TRUE(std::equal(result.begin(), result.end() - 2048, poisoned.begin()));
    EXPECT_EQ(mla_attention(dq, dk, dr, out, pos + 1, rows, 1), cudaErrorInvalidValue);
    EXPECT_EQ(mla_attention(dq.d_ptr + 1, dk, dr, out, pos, rows, 1), cudaErrorInvalidValue);
    EXPECT_EQ(mla_attention(dq, dk, dr.d_ptr + 1, out, pos, rows, 1), cudaErrorInvalidValue);
    EXPECT_EQ(mla_attention(dq, dk, dr, out.d_ptr + 1, pos, rows, 1), cudaErrorInvalidValue);
}

TEST_F(Dsv2Mla, ExtremeAndEqualLogits) {
    CudaVector<float> q(3072), expanded(3*4096), r(3*64), y(2048);
    std::vector<float> data(3*4096), query(3072), out;
    for (size_t s = 0; s < 3; ++s) {
        data[s*4096] = s ? 1000.f : -1000.f;
        data[s*4096 + 128] = float(s*s);
    }
    expanded.upload(data);
    for (float v : {1.f, -1.f, 0.f}) {
        query[0] = v;
        q.upload(query);
        ASSERT_EQ(mla_attention(q, expanded, r, y, 2, 1, 1), cudaSuccess);
        y.download(out);
        ASSERT_NEAR(out[0], v > 0 ? 2.5 : v < 0 ? 0.0 : 5.0/3, 2e-5);
    }
}

uint16_t bf16(float x) { return static_cast<uint16_t>(std::bit_cast<uint32_t>(x) >> 16); }

// Sparse basis matrices make the projection and cache oracle independent
// of the GEMV implementation. Each head selects distinct latent channels.
void weights(test_utils::MoeFixtureFile& f) {
    const std::string p = "model.layers.0.self_attn.";
    std::vector<uint16_t> q(3072*2048), a(576*2048), b(4096*512), o(2048*2048), gamma(512);
    for (size_t i = 0; i < 576; ++i) a[i*2048+i] = bf16(1);
    for (size_t i = 0; i < 512; ++i) gamma[i] = bf16(i%2 ? 1.f : -0.5f);
    for (size_t h = 0; h < 16; ++h) {
        q[h*192*2048 + 600+h] = bf16(1);
        q[(h*192+128)*2048 + 700+h] = bf16(1);
        b[h*256*512 + h] = bf16(0.5f);
        for (size_t j = 0; j < 128; ++j) b[(h*256+128+j)*512 + h+j] = bf16(-0.25f);
    }
    for (size_t i = 0; i < 2048; ++i) o[i*2048+i] = bf16(0.5f);
    f.add(p + "q_proj.weight", {3072,2048}, q);
    f.add(p + "kv_a_proj_with_mqa.weight", {576,2048}, a);
    f.add(p + "kv_a_layernorm.weight", {512}, gamma);
    f.add(p + "kv_b_proj.weight", {4096,512}, b);
    f.add(p + "o_proj.weight", {2048,2048}, o);
    f.write();
}

TEST_F(Dsv2Mla, ProjectionCacheAppendAndReplay) {
    const auto c = lite();
    test_utils::MoeFixtureFile file;
    weights(file);
    const auto path = file.path.string();
    SafetensorsLoader metadata(path);
    VRAMArena arena(path, metadata, c, 1);
    Mla mla(c, 3);
    auto x = test_utils::random_uniform(3*2048, 495);
    for (size_t t = 0; t < 3; ++t) {
        x[t*2048+512] = 2.f;
        std::fill_n(x.begin()+t*2048+513, 63, 0.f);
    }
    CudaVector<float> in(x.size()), out(x.size());
    in.upload(x);
    EXPECT_THROW(mla.forward(arena, 0, 1, 1, in, out), std::invalid_argument);
    EXPECT_THROW(mla.forward(arena, 0, 0, 0, in, out), std::invalid_argument);
    EXPECT_THROW(mla.forward(arena, 1, 0, 1, in, out), std::invalid_argument);
    mla.forward(arena, 0, 0, 3, in, out);
    std::vector<float> result, replay, latent(3*512), rotary(3*64);
    out.download(result);
    ASSERT_EQ(cudaMemcpy(latent.data(), mla.latent(), latent.size()*sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(rotary.data(), mla.rotary(), rotary.size()*sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
    std::vector<double> norm(3*512);
    for (size_t t = 0; t < 3; ++t) {
        double sum = 0;
        for (size_t i = 0; i < 512; ++i) sum += double(x[t*2048+i]) * x[t*2048+i];
        for (size_t i = 0; i < 512; ++i) {
            norm[t*512+i] = x[t*2048+i] * (i%2 ? 1.0 : -0.5) / std::sqrt(sum/512 + 1e-6);
            ASSERT_NEAR(latent[t*512+i], norm[t*512+i], 2e-5);
        }
        for (size_t j = 0; j < 64; ++j) {
            const double want = j == 0 ? 2*std::cos(double(t)) : j == 32 ? 2*std::sin(double(t)) : 0;
            ASSERT_NEAR(rotary[t*64+j], want, 2e-5);
        }
        for (size_t h = 0; h < 16; ++h) {
            // The first rotary pair has unit frequency and unit amplitude.
            double mass[3]{}, total = 0;
            for (size_t s = 0; s <= t; ++s) {
                const double plain = x[t*2048+600+h] * norm[s*512+h] * 0.5;
                const double rope = x[t*2048+700+h] * 2.0 * std::cos(double(t-s));
                total += (mass[s] = std::exp(kScale * (plain + rope)));
            }
            for (size_t j = 0; j < 128; ++j) {
                double ref = 0;
                for (size_t s = 0; s <= t; ++s)
                    ref += mass[s] * norm[s*512+h+j] * (-0.25 * 0.5) / total;
                ASSERT_NEAR(result[(t*16+h)*128+j], ref, 2e-5);
            }
        }
    }

    EXPECT_THROW(mla.forward(arena, 0, 3, 1, in, out), std::invalid_argument);
    for (size_t step : {1u, 2u}) {
        mla.reset();
        for (size_t t = 0; t < 3; t += step) {
            EXPECT_THROW(mla.forward(arena, 0, t, size_t(-1), in, out), std::invalid_argument);
            mla.forward(arena, 0, t, std::min(step, 3-t), in.d_ptr + t*2048, out.d_ptr + t*2048);
        }
        out.download(replay);
        EXPECT_EQ(replay, result);
    }
}

} // namespace
