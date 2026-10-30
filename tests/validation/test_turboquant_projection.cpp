// TurboQuant incoherence rotation (kernels/turboquant_project.cu) against the
// DENSE form of the same operator.
//
// The kernel never builds P = diag(s) H_D / sqrt(D); it runs the butterfly
// factorisation
//     project  (x -> x P)   = FWHT(x (*) s) / sqrt(D)
//     unproject(y -> y P^T) = FWHT(y) (*) s / sqrt(D)
// so these tests pin the factorisation itself (vs an fp64 matrix multiply), the
// exactness of the inverse, and -- the property the whole codec rests on -- that
// the rotation preserves inner products. If the last one ever fails, scores
// computed in the projected basis stop being the true scores and every quality
// claim in docs/TURBOQUANT_KV.md is void.
//
// Both geometries that matter are covered: head_dim 256 (Qwen3.5's gated
// full-attention layers, the target of this work) and 128 (every other
// checkpoint in the tree).
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <vector>

#include "common/cuda_test_utils.h"
#include "common/turboquant_reference.h"
#include "kernels/turboquant_codec.cuh"
#include "kernels/turboquant_project.cuh"

namespace {

namespace tq = blackwell::tq;

class TurboQuantProjection : public test_utils::CudaTest {};

std::vector<uint32_t> make_signs(int dim, uint32_t seed = tq::kDefaultSignSeed) {
    std::vector<uint32_t> signs(tq::sign_mask_words(dim));
    tq::fill_sign_bits(signs.data(), dim, seed);
    return signs;
}

// Runs one direction on the device over [num_tokens][num_heads][head_dim].
std::vector<float> run_rotate(const std::vector<float>& in, int num_tokens, int num_heads,
                              int dim, const std::vector<uint32_t>& signs, bool forward) {
    CudaVector<float> d_in(in.size());
    d_in.upload(in);
    CudaVector<float> d_out(in.size());
    CudaVector<uint32_t> d_signs(signs.size());
    d_signs.upload(signs);

    if (forward)
        launch_tq_project(d_in, d_out, num_tokens, num_heads, dim, d_signs);
    else
        launch_tq_unproject(d_in, d_out, num_tokens, num_heads, dim, d_signs);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> out(in.size());
    d_out.download(out);
    return out;
}

const int kDims[] = {128, 256};

TEST_F(TurboQuantProjection, ButterfliesMatchTheDenseMatrix) {
    constexpr int kTokens = 3, kHeads = 4;
    for (int dim : kDims) {
        SCOPED_TRACE(dim);
        const auto signs = make_signs(dim);
        const auto p = test_utils::tq_projection_dense(dim, signs);
        const auto x = test_utils::random_normal(
            static_cast<size_t>(kTokens) * kHeads * dim, 4242u, 0.8f);

        const auto gpu = run_rotate(x, kTokens, kHeads, dim, signs, /*forward=*/true);

        std::vector<float> ref(x.size());
        for (int row = 0; row < kTokens * kHeads; ++row) {
            std::vector<double> src(dim);
            for (int i = 0; i < dim; ++i) src[i] = x[static_cast<size_t>(row) * dim + i];
            const auto y = test_utils::tq_project_dense(src.data(), p, dim);
            for (int i = 0; i < dim; ++i)
                ref[static_cast<size_t>(row) * dim + i] = static_cast<float>(y[i]);
        }
        // The butterflies sum the same +/-1 terms in a different order, so the
        // gap is pure fp32 summation noise over `dim` terms.
        EXPECT_LT(test_utils::max_rel_error(gpu, ref, 1e-2f), 2e-5f);
    }
}

TEST_F(TurboQuantProjection, UnprojectMatchesTheDenseTranspose) {
    constexpr int kTokens = 2, kHeads = 3;
    for (int dim : kDims) {
        SCOPED_TRACE(dim);
        const auto signs = make_signs(dim, 0xC0FFEEu);
        const auto p = test_utils::tq_projection_dense(dim, signs);
        const auto y = test_utils::random_normal(
            static_cast<size_t>(kTokens) * kHeads * dim, 777u, 0.5f);

        const auto gpu = run_rotate(y, kTokens, kHeads, dim, signs, /*forward=*/false);

        std::vector<float> ref(y.size());
        for (int row = 0; row < kTokens * kHeads; ++row) {
            std::vector<double> src(dim);
            for (int i = 0; i < dim; ++i) src[i] = y[static_cast<size_t>(row) * dim + i];
            const auto x = test_utils::tq_unproject_dense(src.data(), p, dim);
            for (int i = 0; i < dim; ++i)
                ref[static_cast<size_t>(row) * dim + i] = static_cast<float>(x[i]);
        }
        EXPECT_LT(test_utils::max_rel_error(gpu, ref, 1e-2f), 2e-5f);
    }
}

// P P^T = I exactly, so unproject(project(x)) == x. The epilogue of the decode
// kernel is this inverse, and it has to be lossless or every layer leaks error
// into the residual stream.
TEST_F(TurboQuantProjection, RoundTripIsTheIdentity) {
    constexpr int kHeads = 8;
    for (int dim : kDims) {
        SCOPED_TRACE(dim);
        const auto signs = make_signs(dim);
        const auto x = test_utils::random_normal(static_cast<size_t>(kHeads) * dim, 99u);

        const auto projected = run_rotate(x, 1, kHeads, dim, signs, /*forward=*/true);
        const auto back = run_rotate(projected, 1, kHeads, dim, signs, /*forward=*/false);

        EXPECT_LT(test_utils::max_abs_error(back, x), 2e-5f);
    }
}

// THE decisive property: <q P, k P> = <q, k>. The codec quantizes in the
// projected basis precisely because this holds -- the rotation contributes no
// sketching error, only incoherence.
TEST_F(TurboQuantProjection, InnerProductsSurviveTheRotation) {
    constexpr int kHeads = 16;
    for (int dim : kDims) {
        SCOPED_TRACE(dim);
        const auto signs = make_signs(dim);
        const auto q = test_utils::random_normal(static_cast<size_t>(kHeads) * dim, 11u);
        const auto k = test_utils::random_normal(static_cast<size_t>(kHeads) * dim, 22u);

        const auto qp = run_rotate(q, 1, kHeads, dim, signs, /*forward=*/true);
        const auto kp = run_rotate(k, 1, kHeads, dim, signs, /*forward=*/true);

        for (int h = 0; h < kHeads; ++h) {
            double plain = 0.0, rotated = 0.0;
            for (int i = 0; i < dim; ++i) {
                const size_t j = static_cast<size_t>(h) * dim + i;
                plain   += static_cast<double>(q[j]) * k[j];
                rotated += static_cast<double>(qp[j]) * kp[j];
            }
            EXPECT_NEAR(rotated, plain, 1e-4 * std::max(1.0, std::fabs(plain)))
                << "head " << h << " at dim " << dim;
        }
    }
}

// A rotated vector is near-Gaussian whatever the input looked like -- that is
// the entire point of the FWHT stage, and it is what licenses a codebook
// designed for |N(0,1)|. A spiky input (one dominant channel, the hardest case
// for a per-row scale) must come out with its energy spread.
TEST_F(TurboQuantProjection, RotationSpreadsSpikyRowsTowardsGaussian) {
    constexpr int dim = 256;
    const auto signs = make_signs(dim);

    std::vector<float> spike(dim, 0.0f);
    spike[37] = 4.0f;                      // all the energy in one channel
    const auto rotated = run_rotate(spike, 1, 1, dim, signs, /*forward=*/true);

    // Every coordinate of H's row is +/-1/sqrt(D), so a single spike becomes a
    // perfectly flat row: max |y| / rms(y) == 1 against sqrt(D) == 16 before.
    double sumsq = 0.0, peak = 0.0;
    for (float v : rotated) {
        sumsq += static_cast<double>(v) * v;
        peak = std::fmax(peak, std::fabs(static_cast<double>(v)));
    }
    const double rms = std::sqrt(sumsq / dim);
    EXPECT_NEAR(peak / rms, 1.0, 1e-4);
    // ... and the rotation is norm-preserving, so nothing was lost doing it.
    EXPECT_NEAR(std::sqrt(sumsq), 4.0, 1e-4);
}

}  // namespace
